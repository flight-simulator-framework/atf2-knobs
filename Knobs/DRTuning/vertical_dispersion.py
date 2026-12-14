"""Vertical dispersion correction with RFTrack selection and measured ZV response."""

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
                             QPushButton, QSpinBox, QTableWidget, QTableWidgetItem, QAbstractItemView, QVBoxLayout, QWidget)

from Knobs.data_paths import DRTUNING_DIRECTORY
from Knobs.DRCorrection.assessment import changed_indices
from Knobs.DRCorrection.core import Cancelled, Options, load_session
from Knobs.DRCorrection.gui import CorrectionPanel
from .dispersion_archive import measure_and_archive
from .dispersion_source import ZV_FILES,local_time,matrix_caption,measured_time,observation_from_result
from .correction_gui import control
from .dispersion_plot import DispersionPlot, OP_TEMPFILES_DIRECTORY, save_dispersion_png
from .presentation import ControlSplitter, MatrixProgress, plot_and_results, scroll, table_style
from .qm_checkpoint import SaveAndEnd,save_checkpoint
from .zv_checkpoint import open_zv_checkpoint
from .zv_quality import attach_noise, initial_widths
from .zv_direction import verify_direction
from .zv_rf_scan import eligible_zv, measure_all_zvs


class VerticalDispersionPanel(CorrectionPanel):
    plot_type = DispersionPlot
    matrix_activity = pyqtSignal(object)
    baseline_observed = pyqtSignal(object)

    def __init__(self, window, mode):
        self.probe_source = None
        super().__init__(window, mode)
        self.options.dispersion_target_snr = 10.
        self.options.zv_mode_min_snr = 5.
        self.tempfiles_directory=OP_TEMPFILES_DIRECTORY
        self.matrix=None;self.matrix_path=None;self.observation=None
        self.pending_checkpoint=None
        self.baseline_observed.connect(self.plot.correction)
        self.options.count_v = 5
        self.options.bpm_samples = 10
        self.options.preserve_vertical_dispersion_orbit = True
        self.options.dispersion_weight = 1.
        self.options.orbit_weight = .05
        old = self.layout().takeAt(0).widget()
        old.hide()
        self._legacy_container = old

        controls = QWidget()
        left = QVBoxLayout(controls)
        settings = QGroupBox('Measurement')
        form = QFormLayout(settings)
        left.addWidget(settings)
        self.screening = QComboBox()
        self.screening.addItem('Full measured ZV matrix', 'all')
        self.screening.addItem('Current optics (no tune fit)', 'imported')
        self.screening.addItem('Current optics + tune fit', 'fit')
        self.screening.addItem('Saved nominal RFTrack', 'nominal')
        self.screening.setToolTip('Eligible ZVs: 1–8, 17–32, 43–51. Unchecked magnets are skipped.')
        self.set_screening_options()
        self.screening.currentIndexChanged.connect(self.change_screening)
        form.addRow('Response measurement', self.screening)
        maximum = QSpinBox()
        maximum.setRange(1, max(1, sum(map(eligible_zv, window.backend.vcorrectors))))
        maximum.setValue(self.options.count_v)
        form.addRow('Maximum ZVs', maximum)
        self.measurement_form = form
        self.maximum = maximum
        maximum.valueChanged.connect(lambda v: self.set_option('count_v', v))
        for key, label, low, high in (
                ('frequency_change_khz', 'RF span [kHz]', .01, 10.),
                ('corrector_probe_A', 'Fallback probe [A]', .001, 10.),
                ('dispersion_target_snr', 'Minimum response S/N', 1., 100.),
                ('zv_mode_min_snr', 'Minimum mode S/N', 0., 100.),
                ('step_A', 'Max correction [A]', .001, 10.)):
            field = control(form, label, getattr(self.options, key), low, high)
            if key=='corrector_probe_A':
                field.setToolTip('Start from the last successful probe for each ZV. Use this value for missing history.')
            if key=='zv_mode_min_snr':
                field.setToolTip('Reject weak SVD modes and weak direction tests. Zero disables the mode cut.')
            field.valueChanged.connect(lambda value, k=key: self.set_option(k, value))

        fit_box=QGroupBox('Correction weights')
        fit=QFormLayout(fit_box)
        left.addWidget(fit_box)
        for key,label in (('dispersion_weight','Vertical dispersion'),('orbit_weight','Vertical COD change')):
            spin=control(fit,label,getattr(self.options,key),0.,1000.,4)
            spin.setToolTip('Arc BPMs 1–18, 32–64 and 81–96.' if key=='dispersion_weight'
                            else 'COD Y change at MB19R, MB22R–MB24R, MB65R and MB66R.')
            spin.setSingleStep(.01)
            spin.valueChanged.connect(lambda value,k=key:self.set_option(k,value))
        left.addWidget(self.proposal_summary)
        self.full_measure_button = QPushButton('Measure all enabled ZVs')
        self.full_measure_button.setToolTip('Measure the checked ZVs in ranges 1–8, 17–32 and 43–51 directly on the beam.')
        self.find_button = QPushButton('Find ZVs (RFTrack)')
        self.measure_button = QPushButton('Measure selected ZVs')
        self.measure_button.setToolTip('Probe all selected ZVs at each RF setting, then restore the initial RF.')
        self.apply_button = QPushButton('3. Apply / remeasure')
        for widget,action in ((self.full_measure_button,self.measure_enabled_zvs),
                              (self.find_button,self.calculate),(self.measure_button,self.measure_candidates)):
            left.addWidget(widget)
            widget.clicked.connect(lambda _,slot=action:slot())
        row=QHBoxLayout();left.addLayout(row)
        load_response=QPushButton('Select ZV matrix…');load_response.clicked.connect(self.load_measured_response)
        row.addWidget(load_response)
        self.resume_button=QPushButton('Resume interrupted ZV scan…')
        self.resume_button.clicked.connect(self.resume_zv_scan)
        left.addWidget(self.resume_button)
        select=QPushButton('Select BPMs / magnets…');select.clicked.connect(window.selection);row.addWidget(select)
        self.matrix_label=QLabel('No matrix selected');self.matrix_label.setWordWrap(True);left.addWidget(self.matrix_label)
        row=QHBoxLayout();left.addLayout(row)
        self.update_dispersion_button=QPushButton('Update dispersion');self.update_dispersion_button.clicked.connect(self.update_dispersion)
        row.addWidget(self.update_dispersion_button)
        self.recalculate_button.setText('Recalculate');row.addWidget(self.recalculate_button)
        self.direction_button=QPushButton('Test ± direction / fit gain')
        self.direction_button.setToolTip('Test all proposed changes together at nominal and both RF offsets. Restore before Apply.')
        self.direction_button.clicked.connect(self.test_direction)
        left.addWidget(self.direction_button)
        row=QHBoxLayout();left.addLayout(row)
        self.apply_button.setText('Apply / remeasure');self.apply_button.clicked.connect(self.apply);row.addWidget(self.apply_button)
        self.undo_button=QPushButton('Undo last SET');self.undo_button.clicked.connect(self.reset);row.addWidget(self.undo_button)
        row = QHBoxLayout()
        left.addLayout(row)
        for label, action in [('Load target…', self.load_target), ('Save data + plots…', self.save_bundle)]:
            button = QPushButton(label)
            button.clicked.connect(lambda _, slot=action: slot())
            row.addWidget(button)
        self.apply_button.setProperty('applyAction',True)
        for action in (self.full_measure_button,self.measure_button,self.apply_button):
            action.setProperty('primary',True)
        for section in (settings,fit_box):
            left.removeWidget(section)
            left.addWidget(section)
        left.addStretch()
        right = QWidget()
        layout = QVBoxLayout(right)
        self.matrix_progress=MatrixProgress()
        self.matrix_activity.connect(self.matrix_progress.show_activity)
        layout.addWidget(self.matrix_progress)
        self.mode_table=QTableWidget(0,5)
        self.mode_table.setHorizontalHeaderLabels(['Mode','Singular value','Noise','S/N','Decision'])
        self.mode_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.mode_table.verticalHeader().hide()
        self.mode_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.result_tabs.addTab(self.mode_table,'SVD quality')
        self.result_splitter=plot_and_results(self.plot,self.result_tabs)
        layout.addWidget(self.result_splitter,1)
        table_style(self.table)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        split = ControlSplitter(self.layout())
        self.splitter = split
        area = scroll(controls)
        area.setMinimumWidth(340)
        split.addWidget(area)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([355, 900])
        self.refresh()

    def invalidate(self, clear_model_response=False):
        if hasattr(self,'mode_table'):self.mode_table.setRowCount(0)
        changed = self.plot.excluded != frozenset(self.options.excluded_bpms)
        if changed:
            self.plot.set_excluded(self.options.excluded_bpms)
        elif self.plot.data is not None:
            if getattr(self,'observation',None):self.plot.correction(self.observation)
            else:self.plot.clear_data()
        super().invalidate(clear_model_response)

    def change_screening(self):
        self.matrix_progress.hide()
        self.matrix=None;self.matrix_path=None;self.matrix_label.setText('No matrix selected')
        self.response_cache.clear()
        self.set_screening_options()
        self.invalidate()

    def set_screening_options(self):
        choice = self.screening.currentData()
        self.options.model_match_tunes = choice == 'fit'
        self.options.response_source = {'all': 'measured', 'nominal': 'rftrack_nominal'}.get(choice, 'rftrack')

    def calculation_options(self):
        options = super().calculation_options()
        options.plane = 'y'
        full = self.screening.currentData() == 'all'
        if self.matrix is not None and options.response_source == 'measured':
            full = bool(self.matrix.get('full_zv_candidates'))
        options.selection_method = 'all' if full else 'greedy'
        outside = {n for n in self.window.backend.vcorrectors if not eligible_zv(n)}
        if self.matrix is not None and self.matrix.get('matrix_only') and options.response_source=='measured':
            outside.update(set(self.window.backend.vcorrectors)-set(self.matrix['actuators']))
        options.fixed_actuators = tuple(sorted(set(options.fixed_actuators) | outside))
        return options

    def calculate(self, dataset=None):
        self.set_screening_options()
        self.matrix=None;self.matrix_path=None;self.observation=None
        self.matrix_label.setText('No matrix selected');self.response_cache.clear()
        options = self.calculation_options()
        self.invalidate()
        if self.screening.currentData() == 'all' and dataset is None:
            self.measure_and_save(dict(options=asdict(options),proposal=None),'Measure full ZV matrix')
        else:
            stage='proposal' if dataset is None else 'recalculated'
            self.window.start(lambda p:self.window.service.calculate(self.mode,options,p,dataset),
                              lambda data:self.show_result(data,stage),pausable=dataset is None)

    def measure_enabled_zvs(self):
        self.screening.setCurrentIndex(self.screening.findData('all'))
        self.calculate()

    def measure_candidates(self):
        preview = self.data
        if not preview or preview['options']['response_source'] not in ('rftrack', 'rftrack_nominal') or not preview['selected']:
            return
        fields=('mode','options','applied','backend_id','selected','actuators','baseline',
                'model_settings','model_settings_sha256','reference_matrix','constraints')
        proposal={key:preview[key] for key in fields if key in preview}
        self.measure_and_save(dict(options=proposal['options'],proposal=proposal),'Measure selected ZVs')

    def resume_zv_scan(self):
        initial=str(self.pending_checkpoint) if self.pending_checkpoint and self.pending_checkpoint.exists() else self.data_directory()
        path,_=QFileDialog.getOpenFileName(self,'Resume interrupted vertical ZV scan',initial,
                                           'Vertical ZV checkpoint (zv_scan_*.checkpoint.sqlite)')
        if path:
            self.invalidate()
            self.measure_and_save(None,'Resume vertical ZV scan',Path(path))

    def measure_and_save(self, request, label, checkpoint_path=None):
        directory=Path(self.data_directory())
        checkpoint_path=checkpoint_path or directory/f'zv_scan_{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}.checkpoint.sqlite'
        if request is not None:
            request['initial_widths']=initial_widths(self.probe_source, Options(**request['options']))
            if request['initial_widths']:
                self.window.log(f"ZV scan: loading {len(request['initial_widths'])} previous probe widths")
        self.pending_checkpoint=checkpoint_path
        disabled=set(self.options.fixed_actuators)
        self.window.log(f'ZV scan checkpoint: {checkpoint_path}')
        def work(progress):
            with open_zv_checkpoint(checkpoint_path,request) as checkpoint:
                plan=checkpoint.get('request')
                if request is None:
                    state=checkpoint.get('state')
                    planned=(state['identity']['actuators'] if state else
                             plan['proposal']['selected'] if plan['proposal'] else
                             [n for n in self.window.backend.vcorrectors if eligible_zv(n) and n not in plan['options']['fixed_actuators']])
                    conflicts=disabled.intersection(planned)
                    if conflicts:
                        raise ValueError('Saved scan includes currently disabled ZVs: '+', '.join(sorted(conflicts)))
                while True:
                    try:
                        if plan['proposal'] is None:
                            data=measure_all_zvs(self.window.service,Options(**plan['options']),progress,checkpoint=checkpoint)
                        else:
                            data=self.window.service.measure_selected_zvs(plan['proposal'],progress,group_rf=True,checkpoint=checkpoint)
                        break
                    except Cancelled as exc:
                        checkpoint.status('saved_and_ended' if isinstance(exc,SaveAndEnd) else 'interrupted')
                        raise
                    except (ValueError,RuntimeError,OSError) as exc:
                        checkpoint.status('interrupted')
                        self.window.wait_for_measurement_decision(f'{label}: {exc}  |  Checkpoint: {checkpoint_path}')
                path=directory/f'vertical_dispersion_{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}.json'
                try:
                    directory.mkdir(parents=True,exist_ok=True)
                    save_checkpoint(path,data)
                except OSError as exc:
                    return data,f'Matrix measured. Automatic save failed: {exc}. Use Save data + plots.',None
                checkpoint.status('complete')
            message=f'Saved ZV matrix: {path}'
            try:
                checkpoint_path.unlink()
            except OSError as exc:
                message+=f' (completed checkpoint retained: {exc})'
            return data,message,path
        def done(result):
            data,message,self.matrix_path=result
            if self.matrix_path:self.pending_checkpoint=None
            self.show_result(data,'matrix')
            self.proposal_summary.setText(self.proposal_summary.text()+'\n'+message)
            self.window.log(message)
        self.window.start(work,done,label=label,pausable=True,manual_checkpoint=checkpoint_path)

    def data_directory(self):
        return str(DRTUNING_DIRECTORY / f'{datetime.now():%Y}')

    def save_bundle(self, path=None):
        stem = f'vertical_dispersion_{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}'
        return super().save_bundle(path, stem=stem)

    def load_measured_response(self):
        path,_=QFileDialog.getOpenFileName(self,'Select measured vertical ZV matrix',self.data_directory(),ZV_FILES)
        if not path:return
        self.window.start(lambda _:self.read_matrix(path),lambda data:self.select_matrix(data,path),label='Load measured ZV matrix')

    def read_matrix(self,path):
        data=load_session(path)
        opts=data.get('options',{});full=bool(data.get('full_zv_candidates'))
        if (data.get('mode')!='dispersion' or opts.get('plane')!='y' or opts.get('response_source')!='measured'
                or not (full or data.get('rftrack_candidates')) or data.get('kind')!='correctors'
                or data.get('backend_id')!=self.window.backend.identity or list(data['names'])!=list(self.window.backend.bpm_names)
                or data.get('actuator_unit')!=self.window.backend.unit('correctors')
                or not data.get('actuators') or any(not eligible_zv(n) or n not in self.window.backend.vcorrectors for n in data['actuators'])):
            raise ValueError('Select a measured vertical ZV matrix for this machine')
        if data.get('set_blocked_reason'):raise ValueError(data['set_blocked_reason'])
        n=len(data['names']);m=len(data['actuators'])
        valid=np.asarray(data.get('response_valid',data.get('acquisition_valid',data['valid'])),bool)
        matrix=np.asarray(data['response'],float)
        if (len(set(data['actuators']))!=m or valid.shape!=(n,) or matrix.shape!=(2*n,m)
                or not np.isfinite(matrix[np.tile(valid,2)]).all() or np.shape(data.get('full_response'))!=(4*n,m)):
            raise ValueError('Invalid ZV matrix dimensions or BPM data')
        attach_noise(data,self.window.backend)
        keep=('probe_history','zv_response_sem','schema','mode','options','acquisition_options','actuators','actuator_unit','backend_id','kind',
              'names','positions_m','response','full_response','full_signal_labels','signal_labels','source',
              'rftrack_candidates','full_zv_candidates','scan_errors','ignored_readbacks','constraints',
              'model_settings','reference_matrix','matrix_measured_at','selection_model_sha256')
        stamp=measured_time(data)
        data={k:data[k] for k in keep if k in data}
        data['matrix_measured_at']=stamp
        data.update(matrix_only=True,valid=valid,response_valid=valid,target=np.zeros((2,n)))
        return data

    def select_matrix(self,data,path):
        self.matrix=data;self.matrix_path=path
        self.probe_source=data
        self.options.response_source='measured'
        self.response_cache={('measured','y'):data}
        self.invalidate()
        self.matrix_label.setText(matrix_caption(data,'Vertical ZV',path,self.observation))
        if self.observation is not None and 'names' in self.observation:self.plot.correction(self.observation)
        self.proposal_summary.setText('Matrix selected. Recalculate for the current beam.')


    def update_dispersion(self, *, check_start=None, archived=None):
        options=self.calculation_options();self.observation=None
        matrix=self.matrix or {}
        self.invalidate()
        def done(result):
            obs,path=result
            self.window.log(f"Saved vertical dispersion: {path}")
            self.observation=obs;self.plot.correction(obs)
            self.matrix_label.setText(matrix_caption(self.matrix,'Vertical ZV',self.matrix_path,obs))
            self.proposal_summary.setText('Dispersion measured '+local_time(obs['measured_at']))
            save_dispersion_png(self,'vertical_dispersion_measured')
        def measure(_):
            def acquire():
                if check_start is not None:check_start()
                return self.window.service.observe_current_beam('dispersion',options,matrix.get('ignored_readbacks'))
            result=measure_and_archive(self.window.service,options,'vertical',self.data_directory(),acquire,
                                       on_trouble=self.window.wait_for_measurement_decision)
            if archived is not None:archived(result[1])
            return result
        self.window.start(measure,done,label='Measure vertical dispersion')

    def recalculate(self):
        if self.matrix is None:return
        data=self.matrix;obs=self.observation;options=self.calculation_options();options.response_source='measured'
        self.invalidate()
        self.window.start(lambda p:self.window.service.reuse_on_current_beam(data,options,p,observation=obs),
                          lambda result:self.show_result(result,'recalculated'),label='Recalculate vertical correction')

    def show_result(self,data,stage):
        self.display(data)
        save_dispersion_png(self,'vertical_dispersion_'+stage)

    def display(self, data):
        full = bool(data.get('full_zv_candidates'))
        self.options.response_source = data['options']['response_source']
        if self.options.response_source in ('rftrack', 'rftrack_nominal') and not data.get('set_blocked_reason'):
            data['set_blocked_reason'] = 'Measure the selected ZVs before Apply.'
        if self.options.response_source=='measured' and (full or data.get('rftrack_candidates')):
            self.matrix=data;self.observation=observation_from_result(data)
            self.probe_source=data
            self.matrix_label.setText(matrix_caption(data,'Vertical ZV',self.matrix_path,self.observation))
        super().display(data)
        modes=data.get('zv_modes',[])
        self.mode_table.setRowCount(len(modes))
        for i,m in enumerate(modes):
            decision='Use' if m['used'] else 'Low S/N' if m['above_cut'] else 'SVD cutoff'
            snr=f"{m['snr']:.2f}" if m['snr'] is not None else 'Zero noise'
            for j,value in enumerate((str(i+1),f"{m['singular_value']:.4g}",f"{m['noise']:.4g}",snr,decision)):
                self.mode_table.setItem(i,j,QTableWidgetItem(value))
        if data.get('applied'):
            self.response_cache.clear()
            if full or data.get('rftrack_candidates'):
                self.response_cache[('measured', 'y')] = data
            self.refresh()

    def refresh(self):
        super().refresh()
        if not hasattr(self, 'matrix_label'):
            return
        full = self.screening.currentData() == 'all'
        self.measurement_form.setRowVisible(self.maximum, not full)
        self.measure_button.setVisible(not full)
        self.find_button.setVisible(not full)
        enabled = sum(eligible_zv(n) and n not in self.options.fixed_actuators for n in self.window.backend.vcorrectors)
        self.full_measure_button.setEnabled(enabled > 0)
        self.full_measure_button.setText(f'Measure all enabled ZVs ({enabled})')
        data = self.data
        model = bool(data and data['options']['response_source'] in ('rftrack', 'rftrack_nominal'))
        measured = bool(data and (data.get('rftrack_candidates') or data.get('full_zv_candidates')) and
                        data['options']['response_source'] == 'measured')
        matches = bool(data and set(data['options']['excluded_bpms']) == self.plot.excluded)
        missing = set(self.window.backend.bpm_names) - self.plot.excluded - set(data['names']) if model else set()
        reference = data.get('reference_matrix', {}) if model else {}
        missing.difference_update(reference.get('unmapped_bpms', ()))
        candidates = data['selected'] if model and matches and not missing else []
        self.measure_button.setEnabled(bool(candidates))
        ready = measured and matches and not data.get('applied') and not data.get('set_blocked_reason') and bool(len(changed_indices(data)))
        self.apply_button.setEnabled(ready)
        self.direction_button.setEnabled(bool(ready and data['actuator_unit']=='A' and not data.get('direction_check')
                                               and self.options.dispersion_weight>0))
        self.undo_button.setEnabled(bool(self.window.service.undo))
        if not self.response_cache.get(('measured', 'y')) or model:
            self.recalculate_button.setEnabled(False)

        if model and (not matches or missing):
            message = 'BPM selection changed. Find ZVs again.'
        elif measured and not matches and not data.get('applied'):
            message = 'BPM selection changed. Recalculate before Apply.'
        elif model:
            message = 'Selected ZVs: ' + ', '.join(candidates) if candidates else 'No ZV correction proposed.'
        elif measured:
            message = data.get('set_blocked_reason') or (
                'Applied. Dispersion remeasured.' if data.get('applied') else
                'Measured response ready to apply.' if ready else 'No correction proposed.')
        elif self.recalculate_button.isEnabled():
            message = 'Measured response available. Recalculate after changing BPMs.'
        else:
            message = 'Eligible ZVs: 1–8, 17–32, 43–51.' if full else 'Ready to select ZVs.'
        if measured and data.get('full_zv_candidates') and data.get('applied'):
            message = 'Applied. Recalculate uses the measured after-Apply dispersion and saved matrix.'
        if model and reference:
            unmapped = reference['unmapped_bpms'] + reference['unmapped_zvs']
            if unmapped:
                message += '\nOutside reference: ' + ', '.join(unmapped)
        if measured:
            modes=data.get('zv_modes',[])
            if modes:
                weak=sum(m['above_cut'] and not m['used'] for m in modes)
                message+=f"\nSVD: {data['rank']} used · {weak} below mode S/N"
            elif 'zv_response_sem' not in data:
                message+='\nMode S/N unavailable for this matrix.'
            test=data.get('direction_check')
            if test:
                q=test['quality']
                snr=f"{q['snr']:.2f}" if q['snr'] is not None else 'zero noise'
                message+=f"\nTest S/N {snr} · gain {test['gain']:.3f} · RMS {test['before_rms_mm']:.2f} → {test['predicted_rms_mm']:.2f} mm (predicted)"
                message+=f"\nResponse RMS: model {test['model_rms_mm']:.2f} · measured {q['signal_rms']:.2f} mm"
                if test['reason']:message+='\n'+test['reason']+'. Restored.'
        self.proposal_summary.setText(message)

    def test_direction(self):
        if not self.direction_button.isEnabled():return
        data=self.data
        self.invalidate()
        self.run_direction_operation(lambda p:verify_direction(self.window.service,data,p),'tested')

    def run_direction_operation(self,action,stage):
        directory=Path(self.data_directory())
        def work(progress):
            result=action(progress)
            path=directory/f'zv_direction_{stage}_{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}.json'
            try:
                directory.mkdir(parents=True,exist_ok=True)
                save_checkpoint(path,result)
                return result,f'Saved direction {stage}: {path}'
            except OSError as exc:
                return result,f'Could not save direction {stage}: {exc}. Use Save data + plots.'
        def done(output):
            data,message=output
            self.show_result(data,stage)
            t=data['direction_check']
            self.window.log(f"Direction RMS (mm): matrix {t['model_rms_mm']:.3f}, measured {t['quality']['signal_rms']:.3f}, "
                            f"mismatch {t['mismatch_rms_mm']:.3f}, return drift {t['return_drift_rms_mm']:.3f}")
            self.window.log(message)
        self.window.start(work,done,label='Test ZV direction' if stage=='tested' else 'Apply verified ZVs')

    def apply(self):
        data = self.data
        if data is not None and self.apply_button.isEnabled():
            if data.get('direction_check'):
                self.run_direction_operation(lambda p:self.window.service.apply(data,p),'applied')
                return
            self.window.start(lambda progress: self.window.service.apply(data, progress), lambda result:self.show_result(result,'applied'))
