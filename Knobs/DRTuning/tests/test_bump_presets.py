"""Preset selection, live eligibility and disabled position controls."""
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from Knobs.DRCorrection.core import Options
from Knobs.DRTuning.bump_maps import select_geometry,BumpGeometryUnavailable
from Knobs.DRTuning.bump_presets import bump_preset,bump_targets,preset_geometry,_catalog,_responses,ranked_bump_groups
from Knobs.DRTuning.coupling import CouplingService,BumpOptions
from Knobs.DRTuning.tests.test_bump_dispersion import BumpFixture,DispersionFixture


class PresetGeometryTests(unittest.TestCase):
    def test_group_peak_uses_displaced_neighbors_and_keeps_missing_maxima_unranked(self):
        rows = [dict(name=n,current_A=0.,available=True) for n in bump_targets()]
        readings = {r['name']:r for r in rows}
        readings['SF1R.21']['current_A'] = -7.
        readings['SD1R.22']['current_A'] = 1.
        groups = ranked_bump_groups(rows)
        group = next(g for g in groups if 'SD1R.22' in g['candidates'])
        self.assertEqual(group['peak'], 'SF1R.21')
        self.assertEqual(group['current_A'], -7.)
        self.assertEqual(group['candidates'], ['SD1R.22','SF1R.22'])
        self.assertEqual(len({t for g in groups for t in g['candidates']}),68)
        readings['SF1R.21'].update(available=False,current_A=None)
        groups = ranked_bump_groups(rows)
        self.assertFalse(groups[0]['missing'])
        self.assertIn('SF1R.21', next(g for g in groups if 'SD1R.22' in g['candidates'])['missing'])

    def setUp(self):
        self.bpms=['left','right','out1','out2','out3','out4']
        self.v=[f'V{i}' for i in range(4)];self.h=[f'H{i}' for i in range(4)]
        self.selected=self.v+self.h;self.centers=np.zeros(8)
        self.lower=np.full(8,-1.);self.upper=np.full(8,1.)
        def drift(s):
            m=np.eye(4);m[0,1]=s;m[2,3]=s;return m
        positions=dict(zip(self.bpms,[49,51,10,20,80,90]))
        positions.update(zip(self.selected,[45,46,54,55,44,43,56,57]))
        rows={n:dict(matrix=drift(s-50),s_m=s) for n,s in positions.items()}
        rows['target']=dict(matrix=np.eye(4),s_m=50)
        self.table=dict(rows=rows,circumference_m=100,one_turn_matrix=np.eye(4),source='test')
        self.response=np.zeros((12,8))
        for i,n in enumerate(self.bpms[:2]):
            self.response[[i,i+6],:4]=rows[n]['matrix'][[0,2]]
        self.model=SimpleNamespace(bpm_names=self.bpms,vcorrectors=self.v,hcorrectors=self.h,
            actuators={},positions_m=np.array([positions[n] for n in self.bpms]),settings={},check_cancel=lambda:None,
            read=lambda _,names:np.array([self.centers[self.selected.index(n)] for n in names]),
            limits=lambda _,names:np.array([[self.lower[self.selected.index(n)] for n in names],
                                          [self.upper[self.selected.index(n)] for n in names]]))
        self.preset=dict(id='test',internal_bpms=self.bpms[:2],actuators=self.selected)
    def select(self,**kwargs):
        with patch('Knobs.DRTuning.bump_maps.periodic_response',return_value=self.response):
            return select_geometry(self.model,'SF1R.1',kwargs.pop('valid',np.ones(6,bool)),
                preferred=kwargs.pop('preferred',self.preset),table=self.table,amplitude_mm=.1,min_width_mm=.4,**kwargs)
    def test_preset_uses_current_centers_and_bounds_and_records_source(self):
        self.centers[2]=.1;self.lower[2]=-.05;self.upper[2]=.55
        g=self.select()
        self.assertEqual(g['selection']['method'],'preset')
        np.testing.assert_allclose(g['centers'],self.centers)
        np.testing.assert_allclose(g['predicted_range_mm'],[-.15,.45],atol=1.e-7)
    def test_missing_preset_device_falls_back_with_reason(self):
        g=self.select(preferred=dict(self.preset,internal_bpms=['absent','right']))
        self.assertEqual(g['selection']['method'],'automatic')
        self.assertIn('absent',g['selection']['preset_rejection'])
    def test_insufficient_current_budget_is_unavailable_even_if_calibration_fits(self):
        self.lower[:]=-.15;self.upper[:]=.15
        with self.assertRaisesRegex(BumpGeometryUnavailable,'Insufficient current budget'):
            self.select()
    def test_lost_bpms_and_fixed_correctors_are_not_used(self):
        with self.assertRaises(BumpGeometryUnavailable):self.select(valid=np.zeros(6,bool))
        with self.assertRaises(BumpGeometryUnavailable):self.select(fixed=('V0',))
    def test_catalog_has_all_68_verified_combinations(self):
        self.assertEqual(len(bump_targets()),68)
        for target in bump_targets():
            p=bump_preset(target)
            self.assertEqual(len(set(p['internal_bpms'])),2)
            self.assertEqual(len(set(p['actuators'])),8)
            self.assertTrue(all(n.startswith('ZV') for n in p['actuators'][:4]))
            self.assertTrue(all(n.startswith('ZH') for n in p['actuators'][4:]))


class PositionEligibilityTests(unittest.TestCase):
    def setUp(self):
        self.backend=BumpFixture();self.service=CouplingService(self.backend,threading.Event())
        self.targets=['SD1R.1','SF1R.1']
        self.model=SimpleNamespace(bpm_names=self.backend.bpm_names,elements=dict.fromkeys(self.targets),settings={})
    def run_check(self,selection):
        with patch('Knobs.DRTuning.model.ModelManager.prepare',side_effect=AssertionError('No RFTrack')) as model,\
             patch('Knobs.DRTuning.coupling.bump_targets',return_value=self.targets),\
             patch('Knobs.DRTuning.coupling.preset_geometry',side_effect=selection):
            result=self.service.available_targets(BumpOptions(),Options(model_match_tunes=False))
            model.assert_not_called()
        self.assertEqual(self.backend.commands,[])
        return result
    def test_failed_geometry_disables_only_that_position(self):
        report=self.run_check([BumpGeometryUnavailable('BPMs unavailable'),dict(self.backend.geometry(),selection={'method':'preset'},predicted_range_mm=[-.4,.4])])
        self.assertFalse(report['rows'][0]['available']);self.assertTrue(report['rows'][1]['available'])
        self.assertEqual(report['rows'][0]['reason'],'BPMs unavailable')
    def test_io_failure_is_not_misreported_as_unavailable_geometry(self):
        with self.assertRaisesRegex(TimeoutError,'offline'):self.run_check(TimeoutError('offline'))
    def test_changed_settings_discard_availability(self):
        def changed(*args):
            self.backend.offset+=1
            return dict(self.backend.geometry(),selection={'method':'preset'},predicted_range_mm=[-.4,.4])
        with self.assertRaisesRegex(ValueError,'settings changed'):self.run_check(changed)


class PresetBackend(BumpFixture):
    """A linear fixture with real device names and saved response, no RFTrack."""
    def __init__(self,target='SF1R.2'):
        super().__init__()
        from Knobs.DRTuning.hardware import load_hardware_profile
        profile=load_hardware_profile();data=_catalog()
        # Reverse acquisition order and add an unmapped channel to test binding.
        self.bpm_names=list(reversed(data['bpm_names']))+['UNMAPPED']
        self.positions_m=np.r_[list(reversed(data['positions_m'])),0.]
        self.hcorrectors=profile['hcorrectors'];self.vcorrectors=profile['vcorrectors']
        self.currents=dict.fromkeys(self.hcorrectors+self.vcorrectors,0.)
        n=len(self.bpm_names);saved_n=len(data['bpm_names']);preset=bump_preset(target)
        response=_responses()[target];self.response=np.zeros((2*n,len(self.currents)))
        columns=[list(self.currents).index(label) for label in preset['actuators']]
        for j,label in enumerate(data['bpm_names']):
            i=self.bpm_names.index(label)
            self.response[np.ix_([i,i+n],columns)]=response[[j,j+saved_n]]
        # Closure-helper probes also need a measurable orbit response.
        helpers=np.flatnonzero(~np.any(self.response,axis=0))
        self.response[:,helpers]=np.random.default_rng(89).normal(0,1.e-6,(2*n,len(helpers)))
        self.valid=np.ones(n,bool);self.valid[-1]=False
    def orbit(self):
        v=self.response@self.read('correctors',self.hcorrectors+self.vcorrectors);n=len(self.bpm_names)
        self.acquisitions+=1
        return dict(names=self.bpm_names,x=v[:n],y=v[n:],tmit=np.ones(n),valid=self.valid.copy(),position_unit='mm')


class SavedTransportTests(unittest.TestCase):
    def test_all_presets_check_and_target_calibrates_with_rftrack_forbidden(self):
        b=PresetBackend();service=CouplingService(b,threading.Event());opt=BumpOptions(settle_s=0.)
        baseline=b.snapshot()
        with patch('Knobs.DRTuning.model.ModelManager.prepare',side_effect=AssertionError('RFTrack forbidden')) as model,\
             patch('Knobs.DRTuning.bump_maps.transfer_table',side_effect=AssertionError('Tracking forbidden')) as tracking:
            report=service.available_targets(opt,Options(model_match_tunes=True))
            self.assertEqual(len(report['rows']),68);self.assertTrue(all(r['available'] for r in report['rows']))
            self.assertEqual(b.commands,[])
            result=service.calibrate_target('SF1R.2',opt,Options(model_match_tunes=True))
            self.assertTrue(result['calibrated']);self.assertFalse(result['model_match_tunes'])
            self.assertEqual(result['selection']['method'],'preset')
            self.assertEqual(b.snapshot(),baseline)
            model.assert_not_called();tracking.assert_not_called()
    def test_initial_probe_uses_one_fresh_baseline_and_standalone_calibration_remeasures(self):
        backend=PresetBackend();service=CouplingService(backend,threading.Event())
        opt=BumpOptions(settle_s=0.)
        first_reads=[]
        probe=service.probe_column
        def count_at_probe(*args,**kwargs):
            first_reads.append(backend.acquisitions)
            return probe(*args,**kwargs)
        with patch.object(service,'probe_column',side_effect=count_at_probe):
            service.calibrate_target('SF1R.2',opt)
            self.assertEqual(first_reads[0],10)
            geometry=service.prepare('SF1R.2',opt)
            previous=backend.acquisitions
            first_reads.clear()
            service.calibrate(geometry,opt)
            self.assertEqual(first_reads[0]-previous,10)

    def test_frozen_outside_bpm_triggers_fresh_calibration_baseline(self):
        backend=PresetBackend();service=CouplingService(backend,threading.Event())
        opt=BumpOptions(settle_s=0.)
        prepare=service._prepare_target
        def missing_reference(*args):
            geometry,(orbit,valid)=prepare(*args)
            i=geometry['outside_indices'][0]
            valid[i]=False
            orbit[[i,i+len(valid)]]=np.nan
            return geometry,(orbit,valid)
        events=[]
        with patch.object(service,'_prepare_target',side_effect=missing_reference):
            g=service.calibrate_target('SF1R.2',opt,event=events.append)
        self.assertTrue(any(e.get('stage')=='baseline' and 'Measuring baseline' in e['message'] for e in events))
        self.assertTrue(np.isfinite(g['reference_orbit_mm'][g['outside_indices']]).all())

    def test_binding_preserves_reordered_bpm_transport_and_excludes_unmapped_channel(self):
        b=PresetBackend();g=preset_geometry(b,'SF1R.2',b.valid,BumpOptions(),Options())
        p=bump_preset('SF1R.2');n=len(b.bpm_names);i,j=g['internal_indices']
        np.testing.assert_array_equal(g['reconstruction'][:,[i,i+n,j,j+n]],p['reconstruction'])
        self.assertNotIn(n-1,g['outside_indices'])
        np.testing.assert_allclose(g['reconstruction']@g['model_response']@g['model_knob_A_per_mm'],[0,0,1,0],atol=1.e-6)
    def test_missing_bpm_and_current_margin_disable_preset_without_reselection(self):
        b=PresetBackend();opt=BumpOptions();options=Options()
        b.valid[b.bpm_names.index(bump_preset('SF1R.2')['internal_bpms'][0])]=False
        with self.assertRaisesRegex(BumpGeometryUnavailable,'Required preset BPM'):
            preset_geometry(b,'SF1R.2',b.valid,opt,options)
        b.valid[:]=True;magnet=bump_preset('SF1R.2')['actuators'][0];b.currents[magnet]=5.
        with self.assertRaisesRegex(BumpGeometryUnavailable,'current margin'):
            preset_geometry(b,'SF1R.2',b.valid,opt,options)


class PositionEligibilityGuiTests(unittest.TestCase):
    def test_mb12_default_migration_preserves_saved_overrides(self):
        from tempfile import TemporaryDirectory
        from PyQt6.QtCore import QSettings
        from PyQt6.QtWidgets import QApplication
        from Knobs.DRTuning.gui import TuningSession
        app=QApplication.instance() or QApplication([])
        backend=DispersionFixture()
        backend.identity='epics:ATF_DR'
        with TemporaryDirectory() as tmp:
            settings=QSettings(tmp+'/old.ini',QSettings.Format.IniFormat)
            settings.setValue('bpm_defaults_20261209/'+backend.identity,True)
            settings.setValue('excluded_bpms/'+backend.identity,['dr:MB7R'])
            window=TuningSession(backend,bpm_settings=settings)
            try:
                self.assertEqual(set(window.coupling_panel.model_options().excluded_bpms),{'dr:MB7R','dr:MB12R','dr:MB38R','dr:MB81R'})
            finally:
                window.close()
                app.processEvents()

    def test_live_defaults_saved_overrides_and_ranked_eligibility(self):
        from tempfile import TemporaryDirectory
        from PyQt6.QtCore import Qt, QSettings
        from PyQt6.QtWidgets import QApplication
        from Knobs.DRTuning.gui import TuningSession
        app = QApplication.instance() or QApplication([])
        backend = DispersionFixture()
        backend.identity = 'epics:ATF_DR'
        targets = ['SF1R.24', 'SD1R.1', 'SF1R.34', 'SD1R.6', 'SF1R.2',
                   'SF1R.3', 'SF1R.4', 'SF1R.5', 'SF1R.7', 'SD1R.24']
        rows = [dict(name=n, current_A=12-i, available=True) for i,n in enumerate(targets)]
        rows.extend(dict(name=n,current_A=0.,available=True) for n in bump_targets() if n not in targets)
        with TemporaryDirectory() as tmp:
            settings = QSettings(tmp+'/test.ini', QSettings.Format.IniFormat)
            key = 'excluded_bpms/'+backend.identity
            settings.setValue(key, [])
            window = TuningSession(backend, bpm_settings=settings)
            try:
                panel = window.coupling_panel
                self.assertEqual(set(panel.model_options().excluded_bpms),
                                 {'dr:MB1R','dr:MB12R','dr:MB38R','dr:MB61R','dr:MB81R','dr:MB95R'})
                with patch.object(panel,'run',side_effect=lambda work,done,*args:done(rows)):
                    panel.rank()
                    items = [panel.queue_list.item(i) for i in range(panel.queue_list.count())]
                    eligible = [item.data(Qt.ItemDataRole.UserRole) for item in items
                                if item.flags() & Qt.ItemFlag.ItemIsEnabled]
                    self.assertEqual(len(items),34)
                    self.assertEqual(panel.target.count(),68)
                    self.assertEqual(panel.checked_targets(), eligible[:5])
                    item24 = next(it for it in items if it.data(Qt.ItemDataRole.UserRole+3)=='SD1R.24')
                    self.assertFalse(item24.flags() & Qt.ItemFlag.ItemIsEnabled)
                    self.assertIn('MB61R', item24.toolTip())
                    for n in (targets[i] for i in (0,1,2,3,9)):
                        self.assertFalse(panel.target.model().item(panel.target.findData(n)).isEnabled())
                    window.toggle_dispersion_bpm('dr:MB61R')
                    self.assertTrue(panel.target.model().item(0).isEnabled())
                    self.assertNotIn(targets[0], panel.checked_targets())
                    self.assertTrue(item24.flags() & Qt.ItemFlag.ItemIsEnabled)
                    item24.setCheckState(Qt.CheckState.Checked)
                    self.assertIn(targets[0],panel.checked_targets())
                    window.toggle_dispersion_bpm('dr:MB61R')
                    self.assertNotIn(targets[0], panel.checked_targets())
                    panel.rank()
                    self.assertFalse(panel.target.model().item(0).isEnabled())
                    window.set_bpm_selection([])
                    window.save_bpm_selection()
            finally:
                window.close()
            window = TuningSession(backend, bpm_settings=settings)
            try:
                self.assertEqual(window.coupling_panel.model_options().excluded_bpms, ())
            finally:
                window.close()
                app.processEvents()

    def test_gray_positions_cannot_be_selected_for_preparation_and_can_be_rechecked(self):
        from PyQt6.QtWidgets import QApplication
        from Knobs.DRTuning.gui import TuningSession
        app=QApplication.instance() or QApplication([]);window=TuningSession(DispersionFixture())
        try:
            panel=window.coupling_panel
            self.assertTrue(panel.options().use_presets)
            self.assertIn('Default BPMs:',panel.preset_status.text())
            report=dict(rows=[dict(target='SD1R.1',available=False,reason='Insufficient current budget'),
                             dict(target='SF1R.1',available=True,internal_bpms=['left','right'])])
            panel.positions_checked(report)
            self.assertFalse(panel.target.model().item(0).isEnabled())
            self.assertIn('current budget',panel.target.model().item(0).toolTip())
            self.assertEqual(panel.target.currentText(),'SF1R.1')
            panel.target.setCurrentIndex(0)
            with patch.object(window,'error') as error,patch.object(window,'start') as start:
                panel.calibrate();error.assert_called_once();start.assert_not_called()
            panel.step.setValue(3.)
            self.assertIsNone(panel.availability);self.assertTrue(panel.target.model().item(0).isEnabled())
            panel.positions_checked(dict(rows=[]))
            self.assertEqual(panel.target.currentIndex(),-1);self.assertFalse(panel.calibrate_button.isEnabled())
            self.assertEqual(window.backend.commands,[])
        finally:window.close();app.processEvents()
