"""QM dispersion and measured local-bump/XSR controls for DRTuning."""
import copy
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4
import numpy as np
from PyQt6.QtCore import pyqtSignal,Qt,QTimer
from PyQt6.QtGui import QColor,QCursor
from PyQt6.QtWidgets import (QToolTip,QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,QLabel,QComboBox,QCheckBox,
                            QDoubleSpinBox,QPushButton,QTableWidget,QTableWidgetItem,QFileDialog,QLineEdit,QGroupBox,QScrollArea,QSizePolicy,QProgressBar,QListWidget,QListWidgetItem,QMessageBox)
from Knobs.data_paths import DRTUNING_DIRECTORY
from Knobs.DRCorrection.core import serial,Cancelled
from Knobs.DRCorrection.gui import Plot
from .presentation import ControlSplitter, MatrixProgress, plot_and_results
from .dispersion_plot import DispersionPlot, OP_TEMPFILES_DIRECTORY, save_dispersion_png
from .dispersion_archive import measure_and_archive
from .dispersion_source import QM_FILES,local_time,matrix_caption,observation_from_result
from .coupling import CouplingService,BumpOptions,BumpRangeUnavailable,BumpLimitUnavailable
from .bump_fit import historical_sem_floor
from .bump_cross import measure_cross, require_state, restore_half
from .bump_plot import draw_manual_orbit
from .bump_local import helper_count, local_preset
from .bump_maps import BumpGeometryUnavailable
from .model import name as physical_name
from .bump_presets import bump_preset, preset_bpm_issue, ranked_bump_groups
from .dispersion import DispersionService,DispersionOptions,QM_PROBE_PRESETS_A
from .qm_checkpoint import load_checkpoint,prepare_destination,save_checkpoint


def control(form,label,value,minimum,maximum,decimals=3):
    spin=QDoubleSpinBox();spin.setDecimals(decimals);spin.setRange(minimum,maximum);spin.setValue(value)
    spin.setMaximumWidth(150)
    form.addRow(label,spin);return spin


def probe_quality_text(quality):
    if not quality:return ''
    if quality.get('skipped'):return 'Skipped: '+quality['reason']
    return f"{quality['orbit_response_rms_mm']*1000:.3g} / {quality['target_change_mm']*1000:.3g}"


class CorrectionTool(QWidget):
    plot_type=Plot
    update=pyqtSignal(object)
    def __init__(self,window):
        super().__init__();self.window=window;self.result=None
        layout=QVBoxLayout(self);split=ControlSplitter(layout);self.splitter=split
        left=QWidget();self.controls=QVBoxLayout(left);self.form=QFormLayout();self.controls.addLayout(self.form)
        right=QWidget();self.right=QVBoxLayout(right);self.plot=self.plot_type();self.right.addWidget(self.plot,1)
        self.table=QTableWidget();self.table.setMaximumHeight(170);self.right.addWidget(self.table)
        self.status=QLabel();self.status.setWordWrap(True);self.controls.addWidget(self.status)
        self.buttons=QVBoxLayout();self.controls.addLayout(self.buttons)
        self.save_button=QPushButton('Save data + plot');self.save_button.clicked.connect(self.save);self.controls.addWidget(self.save_button)
        self.controls.addStretch();scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setWidget(left)
        split.addWidget(scroll);split.addWidget(right);split.setSizes([340,900])
        self.update.connect(self.on_update)
    def add_button(self,label,slot):
        button=QPushButton(label);button.clicked.connect(slot);self.buttons.addWidget(button);return button
    def set_table(self,headers,rows):
        rows=list(rows)
        self.table.setColumnCount(len(headers));self.table.setHorizontalHeaderLabels(headers);self.table.setRowCount(len(rows))
        for i,row in enumerate(rows):
            for j,value in enumerate(row):self.table.setItem(i,j,QTableWidgetItem(str(value)))
        self.table.resizeColumnsToContents()
    def run(self,action,done,label):
        def guarded(progress):
            try:return action(progress)
            except BaseException:
                self.update.emit(dict(kind='failure',data=copy.deepcopy(self.service.last_result)))
                raise
        self.window.start(guarded,done,label=label)
    def suggested_save_path(self,data):
        return self.window.correction_data_directory()
    def save(self):
        data=self.result
        if data is None:self.window.error('No acquired data to save');return
        path,_=QFileDialog.getSaveFileName(self,'Save correction measurements',str(self.suggested_save_path(data)),'JSON (*.json)')
        if path:
            try:
                dest=Path(path).with_suffix('.json');dest.write_text(json.dumps(serial(data),indent=2,allow_nan=False))
                self.plot.save(dest.with_suffix('.png'));self.window.log('Saved '+str(dest))
            except Exception as exc:self.window.error(str(exc))


class CouplingPanel(CorrectionTool):
    def __init__(self,window):
        super().__init__(window);self.service=CouplingService(window.backend,window.service.cancel)
        self.geometry=None;self.calibration=None;self.points=[];self.samples={};self.fits=[];self.last_orbit=None
        self.last_stage_message=None
        self.orbit_markers=[]
        self.last_bpm_values={}
        self.plot.canvas.mpl_connect('motion_notify_event',self.hover_bump_bpm)
        self.plot.canvas.mpl_connect('button_press_event',self.click_bump_bpm)
        activity=QGroupBox('Current operation');activity_layout=QVBoxLayout(activity)
        self.activity_label=QLabel('Idle — Choose a bump position, then calibrate.')
        self.activity_label.setWordWrap(True);self.activity_label.setStyleSheet('font-size:15px;font-weight:bold;')
        self.activity_currents=QLabel();self.activity_currents.setWordWrap(True)
        self.acquisition_progress=QProgressBar();self.acquisition_progress.setRange(0,10)
        self.acquisition_progress.setFormat('BPM acquisition: idle');self.acquisition_progress.setValue(0)
        self.closure_status=QLabel('Calibration: 1 Baseline → 2 Measure correctors → 3 Solve currents → 4 Close ±Y bumps → 5 Restore')
        self.closure_status.setWordWrap(True)
        for widget in (self.activity_label,self.activity_currents,self.acquisition_progress,self.closure_status):activity_layout.addWidget(widget)
        self.bpm_health=QLabel();self.bpm_health.setWordWrap(True)
        activity_layout.addWidget(self.bpm_health);self.bpm_health.hide()
        self.right.insertWidget(0,activity)
        self.availability=None
        self.last_invalid_bpms=set()
        self.after_task=None;self.queue=[];self.running_queue=False;self.completed=[];self.skipped=[]
        self.queue_states={}
        self.queue_progress=QLabel();self.queue_progress.setWordWrap(True)
        activity_layout.insertWidget(0,self.queue_progress);self.queue_progress.hide()
        self.manual_geometry=None
        self.manual_state={}
        self.manual_orbit=None
        self.pause_requested=False;self.rank_started=False;self.scan_resume=None;self.plot_target=''
        self.tempfiles_directory=OP_TEMPFILES_DIRECTORY
        self.run_data_directory=DRTUNING_DIRECTORY
        targets=QGroupBox('Bump groups by maximum |trim current|')
        target_layout=QVBoxLayout(targets)
        self.queue_list=QListWidget()
        self.queue_list.setAlternatingRowColors(True)
        self.queue_list.setMinimumHeight(180)
        self.queue_list.setStyleSheet('QListWidget::item { padding: 4px; }')
        target_layout.addWidget(self.queue_list)
        selection=QHBoxLayout();target_layout.addLayout(selection)
        for label,count in [('Top 5',5),('All',None),('Clear',0)]:
            button=QPushButton(label);selection.addWidget(button)
            button.clicked.connect(lambda _,n=count:self.select_ranked(n))
        target_actions=QHBoxLayout();target_layout.addLayout(target_actions)
        rank_button=QPushButton('Refresh ranking');rank_button.clicked.connect(self.rank)
        self.queue_button=QPushButton('Run checked in order');self.queue_button.clicked.connect(self.start_queue)
        target_actions.addWidget(rank_button);target_actions.addWidget(self.queue_button)
        self.queue_button.setEnabled(False)
        self.queue_list.itemChanged.connect(self.refresh_queue_button)
        self.cross_trial=None
        self.cross_final_record=None
        cross=QGroupBox('Coupling correction')
        cross_layout=QVBoxLayout(cross);target_layout.addWidget(cross)
        steerers=QHBoxLayout();cross_layout.addLayout(steerers)
        self.cross_zh=[]
        for label,preferred in [('ZH 1','ZH1R'),('ZH 2','ZH3R')]:
            steerers.addWidget(QLabel(label))
            box=QComboBox()
            for n in window.backend.hcorrectors:box.addItem(physical_name(n),n)
            index=box.findText(preferred)
            box.setCurrentIndex(index if index>=0 else min(len(self.cross_zh),box.count()-1))
            steerers.addWidget(box);self.cross_zh.append(box)
        self.cross_objective=QComboBox()
        self.cross_objective.addItems(['Cross response + arc vertical dispersion','Cross response only'])
        cross_layout.addWidget(self.cross_objective)
        optics=QWidget();form=QFormLayout(optics);cross_layout.addWidget(optics)
        self.cross_rf_span=control(form,'Full RF span [kHz]',4.,.01,10.,2)
        self.cross_beta=control(form,'XSR (SR1) βy [m]',2.8,.001,1000.)
        self.cross_spread=control(form,'RMS dp/p [fraction]',.001,.00000001,.1,8)
        self.cross_beta.setToolTip('Shared baseline and half-trial beta. Initial value: reported XSR beta.')
        self.cross_spread.setToolTip('Shared baseline and half-trial energy spread. Initial value: archived MAD-X SIGE.')
        self.cross_objective.currentIndexChanged.connect(lambda index:optics.setVisible(index==0))
        self.cross_button=QPushButton('Measure checked bumps → test half')
        self.cross_button.setProperty('primary',True)
        self.cross_button.clicked.connect(self.run_cross);cross_layout.addWidget(self.cross_button)
        self.cross_summary=QLabel();self.cross_summary.setWordWrap(True);cross_layout.addWidget(self.cross_summary)
        controls=QHBoxLayout();cross_layout.addLayout(controls)
        self.cross_keep=QPushButton('Keep half');self.cross_restore=QPushButton('Restore start')
        self.cross_dispersion=QPushButton('Measure vertical dispersion')
        for button,slot in [(self.cross_keep,self.keep_cross),(self.cross_restore,self.restore_cross)]:
            controls.addWidget(button);button.clicked.connect(slot);button.setEnabled(False)
        cross_layout.addWidget(self.cross_dispersion)
        self.cross_dispersion.clicked.connect(self.measure_final_dispersion);self.cross_dispersion.setEnabled(False)
        for box in self.cross_zh:box.currentIndexChanged.connect(self.refresh_queue_button)
        self.target=QComboBox();self.target.addItems([f'{f}.{i}' for f in ('SD1R','SF1R') for i in range(1,35)])
        single=self.single_target_box=QGroupBox('Single target')
        single_layout=QVBoxLayout(single)
        single_layout.addWidget(self.target)
        manual=QGroupBox('Manual vertical bump');manual_layout=QVBoxLayout(manual)
        self.manual_status=QLabel('First step calibrates the selected target if needed.')
        self.manual_status.setWordWrap(True);manual_layout.addWidget(self.manual_status)
        step_row=QHBoxLayout();manual_layout.addLayout(step_row);step_row.addWidget(QLabel('Step'))
        self.manual_step=QDoubleSpinBox();self.manual_step.setDecimals(3);self.manual_step.setRange(.001,2.)
        self.manual_step.setValue(.05);self.manual_step.setSingleStep(.01);self.manual_step.setSuffix(' mm')
        step_row.addWidget(self.manual_step);step_row.addStretch()
        moves=QHBoxLayout();manual_layout.addLayout(moves)
        self.minus_button=QPushButton('−');self.plus_button=QPushButton('+')
        self.manual_reset=QPushButton('Reset');self.manual_reset.setEnabled(False)
        for btn in (self.minus_button,self.plus_button,self.manual_reset):moves.addWidget(btn)
        self.plus_button.clicked.connect(lambda:self.manual_move(1))
        self.minus_button.clicked.connect(lambda:self.manual_move(-1))
        self.manual_reset.clicked.connect(lambda:self.manual_move(0))
        single_layout.addWidget(manual)
        self.amplitude=control(self.form,'Scan width [mm]',.8,.02,4.)
        self.amplitude.setToolTip('Full scan width. Try centered and shifted windows containing zero, then narrow down to 0.2 mm. A falling XSR minimum at the edge extends the window in 0.2 mm steps.')
        self.probe=control(self.form,'Corrector probe ± [A]',.05,.001,.5)
        self.bump_snr=control(self.form,'Minimum response S/N',5.,1.,100.)
        self.step=control(self.form,'Max change from baseline [A]',2.,.001,5.)
        self.leak=control(self.form,'Outside COD max [µm]',30.,.1,1000.,1)
        self.rms=control(self.form,'Outside COD RMS [µm]',20.,.1,1000.,1)
        self.settle=control(self.form,'Settle before acquisition [s]',1.,0.,60.)
        self.controls.insertWidget(0,QLabel('BPM: 10 updates / XSR: 10 updates\nXSR:PROJ_V_SIGMA — vertical size [µm]'))
        self.localize=QCheckBox('Localize bump at selected sextupole')
        self.localize.setToolTip('Use the nearest usable BPM pair and minimize estimated offsets at other SD/SF magnets. '
                                 'Up to two extra correctors, shared with COD correction. Paired sextupoles may still move together. '
                                 'The queue uses the original preset groups.')
        self.local_previews={}
        self.range_status=QLabel(self.scan_width_text())
        self.range_status.setWordWrap(True);self.controls.insertWidget(1,self.range_status)
        self.preset_status=QLabel();self.preset_status.setWordWrap(True);self.controls.insertWidget(2,self.preset_status)
        self.availability_status=QLabel('Positions not checked against current BPMs / currents.');self.availability_status.setWordWrap(True)
        self.controls.insertWidget(3,self.availability_status)
        self.controls.insertWidget(0,targets)
        matrix_box=QGroupBox('Shared corrector response')
        matrix_layout=QVBoxLayout(matrix_box)
        actions=QHBoxLayout();matrix_layout.addLayout(actions)
        measure_matrix=QPushButton('Measure all ZH/ZV')
        measure_matrix.clicked.connect(self.measure_matrix);actions.addWidget(measure_matrix)
        load_matrix=QPushButton('Load matrix…')
        load_matrix.clicked.connect(self.load_matrix);actions.addWidget(load_matrix)
        self.matrix=None
        self.use_matrix=QCheckBox('Use matrix with current beam');self.use_matrix.setEnabled(False)
        self.use_matrix.toggled.connect(self.toggle_matrix);matrix_layout.addWidget(self.use_matrix)
        self.controls.insertWidget(1,matrix_box)
        check_positions=self.add_button('Check BPMs / current limits',self.check_positions)
        self.calibrate_button=self.add_button('1. Calibrate and close bump',self.calibrate)
        self.scan_button=self.add_button('2. Scan → fit → set optimum',self.scan)
        single_layout.addWidget(self.calibrate_button)
        single_layout.addWidget(self.scan_button)
        self.controls.insertWidget(1,single)
        self.controls.insertWidget(0,self.localize)
        self.reset_button=self.add_button('Restore baseline currents',self.reset)
        for action in (self.queue_button,self.calibrate_button,self.scan_button):action.setProperty('primary',True)
        self.scan_button.setEnabled(False);self.reset_button.setEnabled(False)
        self.manual_locked=(targets,matrix_box,self.target,check_positions,self.amplitude,self.localize,
                            self.probe,self.bump_snr,self.step,self.leak,self.rms,self.settle)
        for widget in (self.amplitude,self.probe,self.bump_snr,self.step,self.leak,self.rms,self.settle):widget.valueChanged.connect(self.settings_changed)
        self.localize.toggled.connect(self.settings_changed)
        self.target.currentIndexChanged.connect(self.invalidate)
        self.status.setText('Choose a bump position, then calibrate its preset BPMs / correctors.\nTarget mm uses saved nominal transport; corrector response is measured here.')
        self.refresh_target_availability();self.preview_preset();self.redraw()
    def toggle_matrix(self,enabled):
        if enabled:self.service.use_response_matrix(self.matrix,current_beam=True)
        else:self.service.response_matrix=None
        self.invalidate()

    def matrix_ready(self,matrix,path):
        self.matrix=matrix
        self.use_matrix.setText(f"Use matrix with current beam ({len(matrix['columns'])} correctors)")
        skipped=matrix.get('skipped',{})
        summary=str(path)
        if skipped:summary+='\nSkipped (current limits): '+', '.join(skipped)
        self.use_matrix.setToolTip(summary);self.use_matrix.setEnabled(True)
        if self.use_matrix.isChecked():self.toggle_matrix(True)
        else:self.use_matrix.setChecked(True)
        self.status.setText(summary);self.window.log(summary)

    def measure_matrix(self):
        opt=self.options();options=self.model_options()
        directory=self.run_data_directory/f'{datetime.now():%Y}'
        path=directory/f'bump_response_{datetime.now():%Y%m%d_%H%M%S_%f}.json'
        state={}
        def work(progress):
            self.service.last_result=None
            prepare_destination(path)
            matrix=self.service.measure_response_matrix(opt,options,state,progress,self.update.emit)
            save_checkpoint(path,matrix)
            return matrix
        self.run(work,lambda matrix:self.matrix_ready(matrix,path),'Measure shared bump response',pausable=True)

    def load_matrix(self):
        path,_=QFileDialog.getOpenFileName(self,'Load measured bump response',
            str(self.run_data_directory/f'{datetime.now():%Y}'),'Bump response (bump_response_*.json);;JSON (*.json)')
        if not path:return
        self.run(lambda _:self.read_matrix(path),lambda matrix:self.matrix_ready(matrix,path),'Load shared bump response')

    def read_matrix(self,path):
        with Path(path).open(encoding='utf-8') as stream:matrix=json.load(stream)
        self.service.validate_response_matrix(matrix)
        return matrix

    def options(self):
        return BumpOptions(amplitude_mm=self.amplitude.value()/2,localize=self.localize.isChecked(),
            calibration_mm=min(.1,self.amplitude.value()/2),probe_A=self.probe.value(),target_snr=self.bump_snr.value(),max_step_A=self.step.value(),
            outside_max_mm=self.leak.value()/1000,outside_rms_mm=self.rms.value()/1000,settle_s=self.settle.value())
    def model_options(self):
        options=copy.deepcopy(self.window.panels['dispersion'].options)
        options.model_match_tunes=False
        return options
    def scan_width_text(self):
        widths=' → '.join(f'{width:.3f}' for width in self.options().scan_widths_mm)
        return f'Full scan width [mm]: {widths}. Center may shift.'
    def preview_preset(self):
        target=self.target.currentData() or self.target.currentText()
        if self.localize.isChecked():
            preset=self.local_previews.get(target)
            self.preset_status.setText('BPM preview: '+', '.join(preset['internal_bpms'])+
                '\nCorrectors: '+', '.join(preset['actuators'])+
                '\nRechecked at baseline. Other SD/SF offsets are estimates.' if preset else 'No local pair selected.')
            return
        preset=bump_preset(target)
        self.preset_status.setText('Default BPMs: '+', '.join(preset['internal_bpms'])+'\nDefault correctors: '+', '.join(preset['actuators'])+
            '\nSaved nominal transport; calibration measures the current response.' if preset else 'No bump position selected.')
    def refresh_target_availability(self):
        options = self.window.panels['dispersion'].options
        usable = {physical_name(n) for n in self.window.backend.bpm_names}
        usable.difference_update(physical_name(n) for n in options.excluded_bpms)
        usable.difference_update(self.last_invalid_bpms)
        fixed = {physical_name(n) for n in options.fixed_actuators}
        self.local_previews={}
        if self.localize.isChecked():
            backend=self.window.backend
            available={physical_name(n) for n in backend.hcorrectors+backend.vcorrectors}-fixed
            usable.difference_update(physical_name(n) for n in self.service.ignored_outside_bpms)
        for box in self.cross_zh:
            for i in range(box.count()):
                box.model().item(i).setEnabled(physical_name(box.itemData(i)) not in fixed)
            if box.currentIndex()>=0 and not box.model().item(box.currentIndex()).isEnabled():
                other = next(b.currentData() for b in self.cross_zh if b is not box)
                box.setCurrentIndex(next((i for i in range(box.count()) if box.model().item(i).isEnabled()
                                          and box.itemData(i)!=other),-1))
        rows = {r['target']: r for r in self.availability['rows']} if self.availability is not None else {}
        enabled = []
        self.target.blockSignals(True)
        for i in range(self.target.count()):
            target = self.target.itemData(i) or self.target.itemText(i)
            preset = bump_preset(target)
            issue = ''
            if preset and self.localize.isChecked():
                try:
                    preset=local_preset(target,preset,usable,available)
                    self.local_previews[target]=preset
                except BumpGeometryUnavailable as exc:
                    issue=str(exc)
            if not issue:
                issue = preset_bpm_issue(preset, usable) if preset else 'No saved preset'
            if not issue and fixed.intersection(preset['actuators']):
                issue = 'Fixed corrector: ' + ', '.join(sorted(fixed.intersection(preset['actuators'])))
            hint = 'Current limits not checked'
            if not issue and self.availability is not None:
                row = rows.get(target, {})
                if row.get('available'):
                    hint = 'Available at last check'
                else:
                    issue = row.get('reason', 'Not checked')
            item = self.target.model().item(i)
            item.setEnabled(not issue)
            item.setToolTip(issue or hint)
            if not issue:
                enabled.append(i)
        if self.target.currentIndex() not in enabled:
            self.target.setCurrentIndex(enabled[0] if enabled else -1)
        self.target.blockSignals(False)
        for i in range(self.queue_list.count()):
            item = self.queue_list.item(i)
            group = self.ranked_groups[item.data(Qt.ItemDataRole.UserRole+3)]
            candidates = group['candidates']
            issues = []
            target = candidates[0]
            for candidate in candidates:
                index = self.target.findData(candidate)
                choice = self.target.model().item(index) if index >= 0 else None
                if choice and choice.isEnabled():
                    target = candidate
                    break
                issues.append(candidate + ': ' + (choice.toolTip() if choice else 'No trim readback'))
            else:
                target = None
            item.setData(Qt.ItemDataRole.UserRole, target or candidates[0])
            if target:
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEnabled)
            else:
                item.setCheckState(Qt.CheckState.Unchecked)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
            if group['missing']:
                peak = 'Peak unknown'
                hint = 'Missing trim readback: ' + ', '.join(group['missing'])
                if not target:
                    hint += '\n' + '\n'.join(issues)
            else:
                peak = f"Peak {group['peak']} {group['current_A']:+.3f} A"
                hint = '' if target else '\n'.join(issues)
            item.setData(Qt.ItemDataRole.UserRole+1, f"{target or candidates[0]}   ·   {peak}")
            item.setData(Qt.ItemDataRole.UserRole+2, hint)
            self.render_queue_item(item,hint)
        self.calibrate_button.setEnabled(bool(enabled))
        self.refresh_queue_button()
        self.refresh_manual()
        status = 'Available at last check' if self.availability is not None else 'Eligible by BPM selection'
        self.availability_status.setText(f'{status}: {len(enabled)}/{self.target.count()}')
        self.preview_preset()

    def clear_availability(self):
        self.availability=None
        self.refresh_target_availability()
    def settings_changed(self,*_):
        self.clear_availability();self.invalidate()
    def invalidate(self,*_):
        self.geometry=None;self.calibration=None;self.scan_button.setEnabled(False)
        if self.manual_geometry is not None:
            self.refresh_manual()
            return
        self.manual_status.setText('First step uses the saved response at the requested amplitude.' if self.service.response_matrix is not None
                                   else 'First step calibrates the selected target if needed.')
        index=self.target.currentIndex()
        self.calibrate_button.setEnabled(index>=0 and self.target.model().item(index).isEnabled())
        self.range_status.setText(self.scan_width_text())
        self.preview_preset()
        target=self.target.currentData() or self.target.currentText()
        self.activity_label.setText('Idle — '+target+' preset ready for calibration.' if index>=0 else 'No available bump position.')
        self.activity_currents.clear();self.acquisition_progress.setValue(0);self.acquisition_progress.setFormat('BPM acquisition: idle')
        self.closure_status.setToolTip('')
        self.closure_status.setText('Calibration: 1 Baseline → 2 Measure response → 3 Solve currents → 4 Close ±Y → 5 Restore')
        self.refresh_manual()

    def refresh_manual(self):
        held=self.manual_geometry is not None
        for widget in self.manual_locked:widget.setEnabled(not held)
        self.localize.setEnabled(not held and not self.running_queue and self.cross_trial is None)
        index=self.target.currentIndex()
        if held:
            g=self.manual_geometry
            options=self.window.panels['dispersion'].options
            used_bpms={g['bpm_names'][i] for i in (*g['internal_indices'],*g['outside_indices'])}
            ready=(not used_bpms.intersection(options.excluded_bpms)
                   and not set(g['actuators']).intersection(options.fixed_actuators))
        else:
            ready=index>=0 and self.target.model().item(index).isEnabled()
        hint='Adjust the held bump by one step.' if held else 'Create or adjust the selected bump.'
        if held and not ready:hint='A required BPM or corrector is excluded. Reset before recalibrating.'
        if self.manual_state.get('restore_pending'):hint='Restoration is incomplete. Retry Reset.'
        for button in (self.plus_button,self.minus_button):
            button.setToolTip(hint)
            button.setEnabled(ready and not self.running_queue and not self.manual_state.get('restore_pending'))
        self.manual_reset.setEnabled(held)
        if held:
            self.calibrate_button.setEnabled(False);self.scan_button.setEnabled(False);self.reset_button.setEnabled(False)

    def manual_move(self,direction):
        held=self.manual_geometry
        delta=direction*self.manual_step.value()
        use_shared=self.service.response_matrix is not None
        if direction and held is None and (use_shared or self.calibration is None or not self.scan_button.isEnabled()):
            self.calibrate(after=lambda g:self.apply_manual(g,delta) if self.geometry is g else None,
                           direct_amplitude=delta if use_shared else None)
            return
        g=held if held is not None else self.calibration
        if g is None:return
        amplitude=round(self.manual_state.get('amplitude_mm',0.)+delta,3) if direction else 0.
        self.apply_manual(g,amplitude,hold_zero=bool(direction and amplitude==0.))

    def apply_manual(self,g,amplitude,*,hold_zero=False):
        if self.manual_geometry is None:self.manual_state={}
        state=self.manual_state
        def work(progress):
            try:return '',self.service.set_manual_bump(g,state,amplitude,self.update.emit,hold_zero=hold_zero)
            except Exception as exc:return str(exc),None
        def done(result):
            error,observation=result
            active=bool(observation is not None or state.get('amplitude_mm') or state.get('restore_pending'))
            self.manual_geometry=g if active else None
            self.manual_orbit=observation
            if state.get('restore_pending'):position='Restore incomplete · retry Reset'
            elif error and active:position=f"Last verified Y {state['amplitude_mm']:+.3f} mm"
            elif error and 'amplitude_mm' not in state:position='Step failed'
            else:position=f"Set Y {state.get('amplitude_mm',0.):+.3f} mm"
            if not active and (error or self.calibration is not g):
                self.invalidate()
            elif not active:
                self.calibrate_button.setEnabled(True);self.scan_button.setEnabled(True)
            self.manual_status.setText(f"{g['target']} · {position}"+(' · '+error if error else ''))
            self.activity_label.setText(self.manual_status.text())
            self.refresh_manual()
            self.redraw()
            if error:self.window.error(error)
            else:self.window.log(self.manual_status.text())
        self.window.start(work,done,label=f"Manual bump {g['target']} {amplitude:+.3f} mm",show_plot=False)
    def check_positions(self):
        opt=self.options();model_options=self.model_options()
        self.clear_availability();self.invalidate()
        self.activity_label.setText('Checking BPMs and current margins for all positions; no magnet writes')
        self.run(lambda p:self.service.available_targets(opt,model_options,p,self.update.emit),self.positions_checked,'Check bump positions (read-only)')
    def positions_checked(self,report):
        self.invalidate();self.availability=report
        self.last_invalid_bpms=set(report.get('invalid_bpms', ()))
        self.refresh_target_availability()
        self.set_table(['Target','Available','Reason / BPMs'],[(r['target'],'Yes' if r['available'] else 'No',
            ', '.join(r['internal_bpms']) if r['available'] else r['reason']) for r in report['rows']])
        self.status.setText('Preset BPMs and current budget checked. Minimum predicted scan width '+f'{self.options().scan_widths_mm[-1]:.3f} mm. No magnet changed.')
    def rank(self):
        def done(rows):
            previous = {self.queue_list.item(i).data(Qt.ItemDataRole.UserRole+3)
                        for i in range(self.queue_list.count())
                        if self.queue_list.item(i).checkState()==Qt.CheckState.Checked} if self.queue_list.count() else None
            selected_target=self.target.currentData() or self.target.currentText()
            self.target.blockSignals(True);self.target.clear()
            self.queue_list.clear()
            for row in rows:
                label=row['name']
                if row['available']:
                    label+=f"   {row['current_A']:+.4f} A"
                    self.target.addItem(label,row['name'])
            self.ranked_groups = {group['key']:group for group in ranked_bump_groups(rows)}
            for group in self.ranked_groups.values():
                item=QListWidgetItem(self.queue_list)
                item.setData(Qt.ItemDataRole.UserRole+3,group['key'])
                item.setCheckState(Qt.CheckState.Unchecked)
            index=self.target.findData(selected_target)
            if index>=0:self.target.setCurrentIndex(index)
            self.target.blockSignals(False)
            self.refresh_target_availability()
            count = 0
            for i in range(self.queue_list.count()):
                item = self.queue_list.item(i)
                if not item.flags() & Qt.ItemFlag.ItemIsEnabled:
                    continue
                selected = count < 5 if previous is None else item.data(Qt.ItemDataRole.UserRole+3) in previous
                if selected:
                    item.setCheckState(Qt.CheckState.Checked)
                    count += 1
            self.invalidate()
            for row in rows:
                if not row['available']:self.window.log(row['name']+': '+row.get('error','Readback unavailable'))
            self.status.setText(f'{len(self.ranked_groups)} bump groups · Ranked by largest absolute SD/SF trim readback in each footprint.')
        self.activity_label.setText('Reading SD/SF currents and ranking by magnitude; no magnet writes')
        self.run(lambda _:self.service.ranked_targets(),done,'Read SD/SF trim currents')

    def showEvent(self,event):
        super().showEvent(event)
        if not self.rank_started and self.window.backend.unit('skews')=='A':
            self.rank_started=True
            QTimer.singleShot(0,self.rank)

    def checked_targets(self):
        items=(self.queue_list.item(i) for i in range(self.queue_list.count()))
        return [item.data(Qt.ItemDataRole.UserRole) for item in items if item.flags() & Qt.ItemFlag.ItemIsEnabled and item.checkState()==Qt.CheckState.Checked]

    def select_ranked(self,count):
        for i in range(self.queue_list.count()):
            item=self.queue_list.item(i)
            if not item.flags() & Qt.ItemFlag.ItemIsEnabled:continue
            item.setCheckState(Qt.CheckState.Checked if count is None or count>0 else Qt.CheckState.Unchecked)
            if count:count-=1

    def render_queue_item(self,item,hint):
        target=item.data(Qt.ItemDataRole.UserRole)
        state,reason=self.queue_states.get(target,('',''))
        if not state and not item.flags() & Qt.ItemFlag.ItemIsEnabled:
            state='Unavailable';reason=item.data(Qt.ItemDataRole.UserRole+2) or hint
        short=self.brief_reason(reason)
        label=item.data(Qt.ItemDataRole.UserRole+1) or target
        item.setText(label+('   · '+state if state else '')+(' — '+short if short else ''))
        group = self.ranked_groups[item.data(Qt.ItemDataRole.UserRole+3)]
        item.setToolTip('\n'.join(filter(None, (reason or hint,
            'Grouped targets: ' + ', '.join(group['candidates']),
            'Nominally displaced SD/SF: ' + ', '.join(group['members'])))))
        colors={'Running':'#175c91','Done':'#166534','Skipped':'#92400e','Paused':'#92400e'}
        item.setData(Qt.ItemDataRole.ForegroundRole,QColor(colors[state]) if state in colors else None)

    @staticmethod
    def brief_reason(reason):
        text=' '.join(reason.split()).split(': ',1)[0]
        return text if len(text)<=60 else text[:57]+'…'

    def queue_state(self,target,state,reason=''):
        self.queue_states[target]=(state,reason)
        for i in range(self.queue_list.count()):
            item=self.queue_list.item(i)
            if item.data(Qt.ItemDataRole.UserRole)==target:
                self.render_queue_item(item,'');break
        counts={s:sum(value[0]==s for value in self.queue_states.values()) for s in ('Done','Skipped')}
        active=next((f'{s} · {n}' for n,(s,_) in self.queue_states.items() if s in ('Running','Paused')),None)
        summary='   |   '.join(filter(None,[active,f"Done {counts['Done']}/{len(self.queue_states)}",f"Skipped {counts['Skipped']}"]))
        if self.skipped:
            last=self.skipped[-1]
            summary+=f"\nLast skipped · {last['target']} — {self.brief_reason(last['reason'])}"
        self.queue_progress.setText(summary)
        self.queue_progress.show()

    def refresh_queue_button(self,*_):
        count=len(self.checked_targets())
        self.queue_button.setText(f'Run checked ({count})')
        self.localize.setEnabled(self.manual_geometry is None and not self.running_queue and self.cross_trial is None)
        self.queue_button.setEnabled(bool(count) and not self.running_queue and self.cross_trial is None)
        if hasattr(self,'cross_button'):
            zh=[box.currentData() for box in self.cross_zh]
            fixed={physical_name(n) for n in self.window.panels['dispersion'].options.fixed_actuators}
            self.cross_button.setEnabled(bool(count and all(zh) and len(set(zh))==2 and
                all(physical_name(n) not in fixed for n in zh) and not self.running_queue and self.cross_trial is None))

    def run_cross(self):
        targets=self.checked_targets()
        steerers=[box.currentData() for box in self.cross_zh]
        opt=self.options();options=self.model_options()
        source_inputs=None
        if self.cross_objective.currentIndex()==0:
            options.frequency_change_khz=self.cross_rf_span.value()
            source_inputs=dict(beta_m=self.cross_beta.value(),sigma_delta=self.cross_spread.value(),
                               assumption='Shared source optics and energy spread at baseline and half')
        path=self.run_data_directory/f'{datetime.now():%Y}'/f'bump_cross_{datetime.now():%Y%m%d_%H%M%S_%f}.json'
        self.invalidate()
        self.reset_button.setEnabled(False)
        self.cross_final_record=None
        self.cross_dispersion.setEnabled(False)
        self.cross_summary.setText('Comparing baseline and half amplitude · '+', '.join(steerers))
        def done(data):
            self.cross_trial=self.cross_final_record=(data,path)
            self.single_target_box.setEnabled(False)
            self.cross_keep.setEnabled(True);self.cross_restore.setEnabled(True);self.cross_dispersion.setEnabled(True)
            self.refresh_queue_button()
            comp=data['comparison'];a,b=data['baseline_xsr'],data['half_xsr']
            lines=[f"{n} → Y/X: {x:.4g} → {y:.4g}" for n,x,y in zip(steerers,comp['baseline'],comp['half'])]
            lines.append(f"XSR: {a['mean']:.3f} ± {a['sem']:.3f} → {b['mean']:.3f} ± {b['sem']:.3f} µm (SEM)")
            lines.append(f"ΔXSR {b['mean']-a['mean']:+.3f} µm · {sum(comp['mask'])} common BPMs · "
                         f"{sum(data['solution']['retained'])}/{len(targets)} fitted modes")
            if 'arc_rms_mm' in comp:
                initial,half=comp['arc_rms_mm']
                lines.append(f"Arc ηy RMS: {initial:.3f} → {half:.3f} mm ({sum(comp['arc_mask'])} BPMs)")
                src=data['source_comparison']
                if 'baseline' in src:
                    first,last=src['dispersion_mm']
                    lines.append(f"XSR (SR1) fitted ηy: {first:+.3f} → {last:+.3f} mm")
                    values=[src[key]['emittance_pm_rad'] for key in ('baseline','half')]
                    labels=['unresolved' if v is None else f'{v:.2f}' for v in values]
                    change='' if None in values else f' (Δ {values[1]-values[0]:+.2f})'
                    lines.append(f"Effective εy: {labels[0]} → {labels[1]} pm rad{change}")
                    lines.append(f"Shared βy {src['inputs']['beta_m']:g} m · RMS dp/p {src['inputs']['sigma_delta']:g}")
                else:
                    lines.append('Effective εy unavailable: '+src['status'])
            self.cross_summary.setText('Half amplitude held\n'+'\n'.join(lines))
            self.activity_label.setText(self.cross_summary.text())
            self.status.setText(str(path));self.window.log(self.cross_summary.text()+'\n'+str(path))
            self.set_table(['Bump','Full proposal [mm]','Applied half [mm]'],
                           [(n,f'{v:+.4f}',f'{v/2:+.4f}') for n,v in zip(targets,data['solution']['full_mm'])])
            figure=self.plot.figure;figure.clear();self.orbit_markers.clear()
            mask=np.asarray(comp['mask']);indices=np.flatnonzero(mask)
            axes=figure.subplots(3 if 'arc_rms_mm' in comp else 2,1,sharex=True)
            for j,(ax,zh) in enumerate(zip(axes,steerers)):
                for key,label in [('baseline_pair','Baseline'),('half_pair','Half')]:
                    response=data[key]['orbit_per_A'][j,1,mask]
                    ax.plot(indices+1,response,'.-',label=label)
                ax.set_ylabel(f'{physical_name(zh)} → Y [mm/A]');ax.grid(alpha=.2);ax.legend()
            if 'arc_rms_mm' in comp:
                arc=np.flatnonzero(comp['arc_mask'])
                for key,label in [('baseline_dispersion','Baseline'),('half_dispersion','Half')]:
                    axes[2].plot(arc+1,data[key]['xy_mm'][1,arc],'.',label=label)
                axes[2].set_ylabel('Arc ηy [mm]');axes[2].grid(alpha=.2);axes[2].legend()
            axes[-1].set_xlabel('BPM index');axes[0].set_title(f"XSR {a['mean']:.3f} → {b['mean']:.3f} µm")
            self.plot.canvas.draw_idle()
            self.splitter.views.setCurrentIndex(1)
        def work(progress):
            try:
                return measure_cross(self.service,targets,steerers,opt,options,path,progress,self.update.emit,source_inputs=source_inputs)
            except Exception as exc:
                self.update.emit(dict(kind='cross_failed',message=str(exc)))
                raise
        self.window.start(work,done,label='Joint bump cross-response trial')

    def finish_cross(self,status):
        self.cross_trial=None
        self.single_target_box.setEnabled(True)
        self.cross_summary.setText(self.cross_summary.text().replace('Half amplitude held',status))
        self.activity_label.setText(self.cross_summary.text())
        for button in (self.cross_keep,self.cross_restore):button.setEnabled(False)
        if status!='Half amplitude accepted':
            self.cross_final_record=None
        self.cross_dispersion.setEnabled(self.cross_final_record is not None)
        self.refresh_queue_button()

    def keep_cross(self):
        if not self.cross_trial:return
        data,path=self.cross_trial
        def accept(_):
            require_state(self.window.backend,data['half_state'])
            save_checkpoint(path,dict(data,status='half accepted'))
            data['status']='half accepted'
        self.window.start(accept,lambda _:self.finish_cross('Half amplitude accepted'),label='Keep half amplitude')

    def restore_cross(self):
        if not self.cross_trial:return
        data,path=self.cross_trial
        def restore(_):
            try:
                restore_half(self.window.backend,data)
            except Exception:
                save_checkpoint(path,data)
                raise
            data['status']='baseline restored';save_checkpoint(path,data)
        self.window.start(restore,lambda _:self.finish_cross('Baseline restored'),label='Restore cross-response start')

    def measure_final_dispersion(self):
        if self.cross_final_record is None:return
        data,path=self.cross_final_record
        def archived(dispersion_path):
            data['final_dispersion_path']=str(dispersion_path)
            save_checkpoint(path,data)
        self.window.open_tool('dispersion')
        self.window.panels['dispersion'].update_dispersion(
            check_start=lambda:require_state(self.window.backend,data['half_state']),archived=archived)

    def start_queue(self):
        self.queue=self.checked_targets()
        if not self.queue:return
        self.service.ignored_outside_bpms=frozenset()
        self.last_bpm_values.clear()
        self.completed=[];self.skipped=[];self.running_queue=True;self.refresh_queue_button()
        self.queue_states.clear()
        self.refresh_target_availability()
        for target in self.queue:self.queue_state(target,'Queued')
        self.next_target()

    def next_target(self):
        if not self.queue:
            self.running_queue=False;self.refresh_queue_button()
            self.refresh_manual()
            summary='Completed: '+(', '.join(row['target'] for row in self.completed) or '0')
            if self.skipped:summary+='\nSkipped: '+', '.join(row['target'] for row in self.skipped)
            self.status.setText(summary);self.activity_label.setText(summary)
            return
        preset=None if self.localize.isChecked() else bump_preset(self.queue[0])
        ignored={physical_name(n) for n in self.service.ignored_outside_bpms}
        missing=ignored.intersection(preset['internal_bpms']) if preset else set()
        if missing:
            target=self.queue.pop(0)
            reason='Required bump BPM excluded during scan: '+', '.join(sorted(missing))
            self.skipped.append(dict(target=target,reason=reason));self.queue_state(target,'Skipped',reason)
            self.window.log(target+' · '+reason)
            self.after_worker(self.next_target)
            return
        index=self.target.findData(self.queue[0])
        self.queue_state(self.queue[0],'Running')
        if index<0 or not self.target.model().item(index).isEnabled():
            self.recovery('Selected target unavailable: '+self.queue[0],self.next_target)
            return
        self.target.setCurrentIndex(index)
        for i in range(self.queue_list.count()):
            if self.queue_list.item(i).data(Qt.ItemDataRole.UserRole)==self.queue[0]:
                self.queue_list.setCurrentRow(i)
                break
        self.calibrate()

    def after_worker(self,action):
        if self.window.tabs.isEnabled() and not self.window._active_bump_plot:QTimer.singleShot(0,action)
        else:self.after_task=action

    def run(self,action,done,label,*,pausable=False,show_plot=True):
        recovery_data=None
        def start():
            self.pause_requested=False
            if self.running_queue:self.queue_state(self.queue[0],'Running')
            self.window.start(work,finished,label=label,pausable=pausable,show_plot=show_plot)

        target=self.queue[0] if self.running_queue else self.target.currentData() or self.target.currentText()
        def work(progress):
            try:
                if recovery_data and recovery_data.get('restoration_error'):
                    self.service.reset(recovery_data)
                    self.service.verify_geometry(recovery_data.get('pending_geometry') or recovery_data.get('calibration',recovery_data))
                    recovery_data.pop('restoration_error',None)
                self.service.last_result=None
                return action(progress)
            except Exception as exc:
                partial=self.service.last_result
                if isinstance(exc,BumpRangeUnavailable) and partial and partial.get('restored') and not partial.get('restoration_error'):
                    g=partial.get('pending_geometry') or partial.get('calibration',partial)
                    exhausted_helpers=self.running_queue and helper_count(g)>=2
                    if g.get('target')==target and (isinstance(exc,BumpLimitUnavailable) or exhausted_helpers):
                        try:
                            self.service.verify_geometry(g)
                            self.service.check()
                        except Cancelled as cancel:
                            return dict(bump_error=str(cancel),cancelled=True,partial=partial)
                        except Exception as check:
                            partial.update(restored=False,restoration_error=str(check))
                            return dict(bump_error='Baseline verification failed: '+str(check),cancelled=False,partial=partial)
                        return dict(skip_target=g['target'],reason=str(exc),partial=partial)
                return dict(bump_error=str(exc),cancelled=isinstance(exc,Cancelled),partial=partial)
        def finished(value):
            nonlocal recovery_data
            if not isinstance(value,dict) or 'bump_error' not in value:
                if isinstance(value,dict) and 'skip_target' in value:self.finish_skipped(value)
                else:done(value)
                # A request can arrive after the worker has committed the point or target.
                if self.pause_requested and self.after_task is not None:
                    next_action=self.after_task
                    self.after_task=lambda:self.recovery('Paused before the next operation.',next_action)
                else:self.pause_requested=False
                return
            partial=value['partial']
            recovery_data=partial
            self.on_update(dict(kind='failure',data=partial))
            message=value['bump_error']
            if self.pause_requested and value['cancelled'] and not (partial and partial.get('restoration_error')):
                points=len((partial or {}).get('points',()))
                message=f'Operator pause · {points} completed XSR points retained.'
                if partial and partial.get('restored'):message+=' Baseline restore commands completed.'
                self.activity_label.setText(message)
                self.window.operation_status.setText(message)
                self.window.log(message)
            else:
                self.window.error(message)
            if value['cancelled'] and not self.pause_requested:
                self.stop_queue(message);return
            if partial and partial.get('schema')=='dr-coupling-bump-1' and (partial.get('restored') or partial.get('restoration_error')):
                self.scan_resume=partial
            self.after_worker(lambda:self.recovery(message,start))
        start()

    def finish_skipped(self,value):
        target=value['skip_target'];reason=value['reason']
        self.result=value['partial']
        stamp=datetime.now()
        directory=self.run_data_directory/f'{stamp:%Y}'
        path=directory/f'bump_skipped_{target}_{stamp:%Y%m%d_%H%M%S_%f}.json'
        record=dict(target=target,status='skipped',reason=reason,baseline_verified=True)
        try:
            directory.mkdir(parents=True,exist_ok=True)
            if self.result and self.result.get('points'):
                record['plot']=str(self.save_xsr_plot(target,self.result,path.with_suffix('.png').name))
            save_checkpoint(path,dict(record,result=self.result))
        except OSError as exc:
            message=f'{target}: failed to save skipped target: {exc}'
            self.after_worker(lambda:self.recovery(message,lambda:self.finish_skipped(value)))
            return
        self.skipped.append(dict(record,path=str(path)))
        if self.running_queue:self.queue_state(target,'Skipped',reason)
        self.window.log(f'{target} skipped. Baseline verified. {reason}\n{path}')
        self.scan_resume=None
        self.invalidate();self.reset_button.setEnabled(False)
        self.status.setText(f'{target} skipped: {reason}. Baseline verified.')
        self.activity_label.setText(self.status.text())
        if self.running_queue:
            self.queue.pop(0);self.after_worker(self.next_target)

    def recovery(self,message,retry):
        self.pause_requested=False
        if self.running_queue and self.queue:self.queue_state(self.queue[0],'Paused',message)
        box=QMessageBox(self)
        box.setWindowTitle('Bump paused')
        box.setText((self.plot_target+'\n' if self.plot_target else '')+message)
        end=box.addButton('Save and end',QMessageBox.ButtonRole.RejectRole)
        resume=box.addButton('Resume',QMessageBox.ButtonRole.AcceptRole)
        box.setDefaultButton(end);box.exec()
        if box.clickedButton() is resume:
            retry();return
        data=dict(error=message,completed=self.completed,skipped=self.skipped,pending=self.queue,partial=self.result,
                  live_samples=[dict(phase=phase,amplitude_mm=a,xsr=xsr) for (phase,a),xsr in self.samples.items()])
        directory=self.run_data_directory/f'{datetime.now():%Y}'
        dest=directory/f'bump_{datetime.now():%Y%m%d_%H%M%S_%f}.json'
        while True:
            try:
                dest.parent.mkdir(parents=True,exist_ok=True)
                temporary=dest.with_name(dest.name+'.part')
                temporary.write_text(json.dumps(serial(data),allow_nan=False),encoding='utf-8')
                temporary.replace(dest)
                self.window.log('Saved '+str(dest))
                break
            except OSError as exc:
                self.window.error(str(exc))
                path,_=QFileDialog.getSaveFileName(self,'Save interrupted bump run',str(dest),'JSON (*.json)')
                if not path:
                    QTimer.singleShot(0,lambda:self.recovery(message,retry))
                    return
                dest=Path(path)
        self.stop_queue(message)

    def stop_queue(self,reason):
        if self.running_queue and self.queue:
            self.queue_state(self.queue[0],'Stopped',reason)
            for target in self.queue[1:]:self.queue_state(target,'Not run')
        self.running_queue=False;self.queue=[];self.refresh_queue_button();self.invalidate()

    def save_xsr_plot(self,target,result,filename):
        from matplotlib.figure import Figure
        figure=Figure(figsize=(8,5),layout='constrained')
        self.draw_xsr(figure.subplots(),target,result['points'],result.get('fits',[]),
                      [(p['amplitude_mm'],p['xsr']) for p in result['points']])
        self.tempfiles_directory.mkdir(parents=True,exist_ok=True)
        dest=self.tempfiles_directory/filename
        figure.savefig(dest,dpi=150)
        return dest

    def finish_scan(self,result,*,stamp=None):
        stamp=stamp or datetime.now()
        target=result['calibration']['target']
        try:
            dest=self.save_xsr_plot(target,result,f'bump_{target}_{stamp:%Y%m%d_%H%M%S_%f}.png')
            if result['fits'] and result['fits'][-1].get('point_count'):
                points=result['points'];fit=result['fits'][-1]
                source=result.get('optimum_source','fit')
                reference=min(p['xsr']['mean'] for p in points[:-1]) if source=='measured' else fit['predicted_size_um']
                def summary_point(p):
                    return dict(amplitude_mm=p['amplitude_mm'],requested_amplitude_mm=p['requested_amplitude_mm'],
                                phase=p['phase'],mean_um=p['xsr']['mean'],sem_um=p['xsr']['sem'],
                                ignored_outside_bpms=p.get('orbit',{}).get('ignored_bpms',[]))
                summary=dict(schema='dr-bump-xsr-history-1',target=target,machine=self.window.backend.identity,
                    median_sem_um=float(np.median([p['xsr']['sem'] for p in points[:-1]])),
                    verification_error_um=result['final']['xsr']['mean']-reference,optimum_source=source,
                    points=[summary_point(p) for p in points],
                    other_window_points=[summary_point(p) for p in result.get('other_window_points',[])],
                    scan_decisions=result.get('scan_decisions',[]),range_failures=result.get('range_failures',[]),
                    edge_rejections=result.get('edge_rejections',[]),fits=result['fits'],sem_floor_um=result['sem_floor_um'],xsr_bounds_mm=result['xsr_bounds_mm'],
                    kept_baseline=result.get('kept_baseline',False),final_amplitude_mm=result['final_amplitude_mm'])
                history=self.run_data_directory/f'{stamp:%Y}'/dest.with_suffix('.xsr.json').name
                history.parent.mkdir(parents=True,exist_ok=True)
                save_checkpoint(history,summary)
        except Exception as exc:
            message='Scan complete. XSR result export failed: '+str(exc)
            self.after_worker(lambda:self.recovery(message,lambda:self.finish_scan(result,stamp=stamp)))
            return
        self.window.log('Saved '+str(dest))
        self.completed.append(dict(target=target,result=result,plot=str(dest)))
        if self.running_queue:self.queue_state(target,'Done')
        self.scan_resume=None
        if self.running_queue:
            self.queue.pop(0)
            self.after_worker(self.next_target)
    def calibrate(self,*,after=None,direct_amplitude=None):
        if self.target.currentIndex()<0 or not self.target.model().item(self.target.currentIndex()).isEnabled():
            self.window.error('Choose an available bump position; recheck BPMs / current limits');return
        target=self.target.currentData() or self.target.currentText();opt=self.options();options=self.model_options()
        self.plot_target=target;self.scan_resume=None
        if not self.running_queue:
            self.last_bpm_values.clear()
            self.completed=[];self.skipped=[]
            self.service.ignored_outside_bpms=frozenset()
        self.geometry=None;self.calibration=None;self.result=None;self.scan_button.setEnabled(False)
        self.points=[];self.fits=[];self.samples={};self.last_orbit=None;self.last_stage_message=None
        self.redraw()
        direct=direct_amplitude is not None
        self.activity_label.setText(target+': Checking preset BPMs and baseline currents.')
        self.activity_currents.clear();self.acquisition_progress.setValue(0)
        self.closure_status.setText('Preparing measured response for the requested manual step.' if direct else
            'Single-corrector probes also move outside COD. Y bump closure follows response measurement.')
        def work(progress):
            if direct:
                return self.service.prepare_manual_target(target,direct_amplitude,opt,options,progress,self.update.emit)
            return self.service.calibrate_target(target,opt,options,progress,self.update.emit)
        def done(value):
            self.geometry=value;self.result=value
            self.set_table(['Corrector','Baseline [A]','Measured knob [A/mm]'],zip(value['actuators'],value['centers'],value['knob_A_per_mm']))
            shared=len(value.get('shared_columns',[]));total=len(value['actuators'])
            summary=f'Response: {shared} shared, {total-shared} measured here.'
            if direct:
                self.status.setText(f"{target} · {summary} Setting manual bump {direct_amplitude:+.3f} mm.")
            else:
                self.calibration=value;self.scan_button.setEnabled(True)
                self.status.setText(f"{target} calibrated in both signs. {summary} Baseline restored. Ready for XSR scan.")
                self.activity_label.setText(target+': Calibration complete; baseline currents verified. Ready to scan.')
            if self.running_queue:self.after_task=self.scan
            elif after:self.after_worker(lambda:after(value))
        self.run(work,done,'Prepare direct manual bump' if direct else 'Calibrate preset bump',
                 pausable=True,show_plot=after is None)
    def scan(self):
        if self.calibration is None:return
        opt=self.options();g=copy.deepcopy(self.calibration)
        self.points=[];self.samples={};self.fits=[];self.redraw()
        def done(value):
            if value.get('skip_reason'):
                self.finish_skipped(dict(skip_target=g['target'],reason=value['skip_reason'],partial=value));return
            self.calibration=value['calibration']
            self.result=value;self.scan_button.setEnabled(False)
            kept_baseline=value.get('kept_baseline',False)
            self.calibrate_button.setEnabled(kept_baseline);self.reset_button.setEnabled(not kept_baseline)
            setting='Baseline currents kept (0 mm)' if kept_baseline else f"Set {value.get('optimum_source', 'fit')} optimum {value['final_amplitude_mm']:+.4f} mm"
            self.status.setText(f"{setting}; XSR {value['final']['xsr']['mean']:.3f} µm.\nCalibrate again before another scan.")
            self.activity_label.setText('Scan complete — '+setting)
            self.finish_scan(value)
        def measure(p):
            if not self.scan_resume:
                self.service.xsr_history_floor_um=historical_sem_floor(self.run_data_directory,self.window.backend.identity,legacy_directory=self.tempfiles_directory)
                self.update.emit(dict(kind='scan_restart',target=g['target']))
            return self.service.scan(g,opt,p,self.update.emit,resume=self.scan_resume)
        self.run(measure,done,'Local bump / XSR minimization',pausable=True)
    def reset(self):
        if self.result is None:return
        data=self.result
        def done(_):
            self.invalidate();self.reset_button.setEnabled(False);self.status.setText('Baseline currents restored. Calibrate again.')
            self.activity_label.setText('Baseline restore commands sent. Ready to recalibrate.')
        self.activity_label.setText('Sending baseline-current restore commands to all correctors')
        self.run(lambda _:self.service.reset(data),done,'Restore local bump currents')
    def on_update(self,event):
        kind=event['kind']
        if kind=='cross_failed':
            self.cross_summary.setText('Trial stopped · '+event['message'])
            self.activity_label.setText(self.cross_summary.text())
            return
        if kind=='bpm_health':
            held=', '.join(event['frozen'])
            self.bpm_health.setText('Temporarily excluded BPMs: '+held)
            self.bpm_health.setVisible(bool(held))
            if held:self.window.log(self.bpm_health.text())
            if event['recovered']:self.window.log('BPM updates resumed: '+', '.join(event['recovered']))
            return
        if kind=='scan_restart':
            self.plot_target=event['target'];self.points=[];self.samples={};self.fits=[];self.last_orbit=None
            self.redraw();return
        if kind=='scan_decision':
            self.window.log(event['message']);return
        if kind=='xsr_bounds':
            low,high=event['bounds']
            self.range_status.setText(f'Expanded XSR window: {low:+.3f} to {high:+.3f} mm.');return
        if kind=='scan_history':
            self.plot_target=event['target'];self.points=list(event['points']);self.fits=list(event['fits'])
            self.samples={(p['phase'],p['amplitude_mm']):p['xsr'] for p in self.points}
            self.redraw();return
        if kind=='status':
            self.activity_label.setText(event['message'])
            if 'samples' in event:
                self.acquisition_progress.setRange(0,event['total']);self.acquisition_progress.setValue(event['samples'])
                self.acquisition_progress.setFormat(f"BPM updates: {event['samples']}/{event['total']}")
            else:
                self.acquisition_progress.setRange(0,10);self.acquisition_progress.setValue(0)
                self.acquisition_progress.setFormat('BPM acquisition: idle')
            if 'magnets' in event:
                currents=[];readbacks=event.get('readback_A')
                for i,(n,base,command) in enumerate(zip(event['magnets'],event['baseline_A'],event['command_A'])):
                    text=f'{n}: baseline {base:+.4f} → command {command:+.4f} A'
                    if readbacks is not None:text+=f' / readback {readbacks[i]:+.4f} A'
                    currents.append(text)
                self.activity_currents.setText('\n'.join(currents))
            elif event['stage']!='bpm_retry':self.activity_currents.clear()
            marker=(event['stage'],event['message'])
            if marker!=self.last_stage_message:
                self.window.log(event['message']);self.last_stage_message=marker
            return
        if kind=='geometry':
            self.geometry=event['data']
            if self.geometry.get('local_shape'):
                description='BPMs: '+', '.join(self.geometry['internal_bpms'])+'\nCorrectors: '+', '.join(self.geometry['actuators'])
                self.preset_status.setText(description)
                self.window.log(self.geometry['target']+' · '+description)
            return
        if kind=='sample':
            self.samples[(event['phase'],event['amplitude_mm'])]=event['xsr']
            self.status.setText(f"{event['phase']}: {event['amplitude_mm']:+.4f} mm\nXSR updates {event['xsr']['count']}/10; mean {event['xsr']['mean']:.3f} µm")
            self.activity_label.setText(f"Acquiring XSR: {event['phase']} / Y {event['amplitude_mm']:+.4f} mm")
            self.acquisition_progress.setRange(0,10);self.acquisition_progress.setValue(event['xsr']['count'])
            self.acquisition_progress.setFormat(f"XSR updates: {event['xsr']['count']}/10")
        elif kind=='point':
            point=event['point'];self.points.append(point)
            self.samples[(point['phase'],point['amplitude_mm'])]=point['xsr']
        elif kind=='fit':self.fits[event.get('index',len(self.fits)):]=[event['fit']]
        elif kind=='orbit':
            self.last_orbit=event
            state=event['state'];closed='Closure passed' if event.get('closed') else 'Checking / correcting closure'
            limits=f"Limits: max {self.leak.value():g} µm / RMS {self.rms.value():g} µm"
            planes=np.asarray(event['outside']).reshape(2,-1)*1000
            planes=planes[:,np.isfinite(planes).all(axis=0)]
            cod='\n'.join(f'{axis}: max {max(abs(row)):.2f} µm / RMS {np.sqrt(np.mean(row**2)):.2f} µm'
                           for axis,row in zip(('H','V'),planes))
            estimates=event.get('other_sextupoles_y_mm',{})
            if estimates:
                peak=max(estimates,key=lambda n: abs(estimates[n]))
                source='BPM + model' if peak in event['estimate_bpm_pairs'] else 'model only'
                limits+=f'\nLargest other ΔY: {peak} {1000*estimates[peak]:+.1f} µm ({source})'
            errors=event.get('internal_error_xy_mm',{})
            self.closure_status.setToolTip('\n'.join(
                f'{n}  ΔX {v[0]*1000:+.1f} µm   ΔY {v[1]*1000:+.1f} µm' for n,v in errors.items()))
            if errors:
                rms=np.sqrt(np.mean([v[1]**2 for v in errors.values()]))
                limits+=f'\nLocal BPM ΔY vs model: RMS {1000*rms:.1f} µm ({len(errors)} BPMs)'
            self.closure_status.setText(f"{closed} / correction {event['iteration']}\n"
                f"Estimated delta Y {state[2]:+.4f} mm (target {event['amplitude_mm']:+.4f}) / delta X {state[0]:+.4f} mm\n"
                f"Outside COD\n{cod}\n{limits}")
        elif kind=='range':
            selected=event['scan_range'];low,high=selected['bounds_mm']
            self.range_status.setText(f'Scan range {low:+.3f} to {high:+.3f} mm; width {selected["width_mm"]:.3f} mm'+
                (' (reduced)' if selected['fallback'] else '')+'.')
        elif kind=='failure':
            if event.get('data') is not None:self.result=event['data']
            self.scan_button.setEnabled(False);self.calibrate_button.setEnabled(False)
            if self.result is not None:self.reset_button.setEnabled(bool(self.result.get('restoration_error')))
            self.status.setText('Operation failed / cancelled. See restoration status in the detailed log; acquired data can be saved.')
            self.range_status.setText('Scan stopped. See saved range checks and restoration status.')
            data=event.get('data') or {}
            restoration=('Restoration failed: '+data['restoration_error'] if data.get('restoration_error') else
                         'Baseline restore commands sent' if data.get('restored') else 'Check detailed log for restoration status')
            previous=self.activity_label.text()
            self.activity_label.setText('Stopped / '+restoration+'\nLast operation: '+previous+('\n'+str(data['error']) if data.get('error') else ''))
            self.acquisition_progress.setFormat('Acquisition stopped')
        self.redraw()
    @staticmethod
    def draw_xsr(ax,target,points,fits,samples):
        for a,xsr in samples:
            ax.scatter(np.full(xsr['count'],a),xsr['values'],s=9,alpha=.3,color='C0')
        for i,p in enumerate(points):
            ax.errorbar(p['amplitude_mm'],p['xsr']['mean'],yerr=p['xsr']['sem'],fmt='o',color='C0',
                        label='10-update mean ± SEM' if i==0 else None)
        if fits:
            fit=fits[-1]
            best=fit['best_mm'];bracketed=fit.get('bracketed',True)
            label=f'Fit {len(fits)}: '+(f'{best:+.4f} mm' if bracketed else 'minimum not bracketed')
            if bracketed and fit.get('ci95_mm'):
                lo,hi=fit['ci95_mm'];label+=f' (95% CI {lo:+.3f} to {hi:+.3f})'
            ax.plot(fit['amplitude_mm'],fit['size_um'],color='C1',label=label)
            if bracketed:ax.axvline(best,color='C1',linestyle=':',alpha=.65)
        ax.set(xlabel='Vertical displacement at SD/SF [mm]',ylabel='XSR σy [µm]',title=f'{target}  XSR σy')
        if points or fits:ax.legend(fontsize=8)
        ax.grid(alpha=.2)

    def bump_marker_at(self,event):
        if event.inaxes is None or self.plot.canvas.toolbar.mode:return None
        best=None
        for line,names in self.orbit_markers:
            if event.inaxes is not line.axes:continue
            xy=line.get_xydata()
            pixels=line.axes.transData.transform(xy)
            distances=np.hypot(pixels[:,0]-event.x,pixels[:,1]-event.y)
            for i in np.flatnonzero(distances<=7):
                if best is None or distances[i]<best[0]:
                    best=(distances[i],names[i],*xy[i],line.get_marker()=='x')
        return best

    def hover_bump_bpm(self,event):
        hit=self.bump_marker_at(event)
        if hit is None:
            QToolTip.hideText()
            return
        _,bpm,s,delta,stale=hit
        action='include' if bpm in self.service.ignored_outside_bpms else 'exclude'
        label='Last ΔCOD' if stale or action=='include' else 'ΔCOD'
        QToolTip.showText(QCursor.pos(),f'{bpm} · s {s:.2f} m · {label} {delta*1000:+.1f} µm\nClick to {action} H and V',self.plot.canvas)

    def click_bump_bpm(self,event):
        if event.button!=1 or event.dblclick:return
        hit=self.bump_marker_at(event)
        if hit is None:return
        bpm=hit[1]
        self.service.ignored_outside_bpms=self.service.ignored_outside_bpms.symmetric_difference([bpm])
        state='excluded' if bpm in self.service.ignored_outside_bpms else 'included'
        self.window.log(f'{self.plot_target} · {bpm} {state} for outside COD')
        self.redraw()

    def redraw(self):
        self.orbit_markers.clear()
        figure=self.plot.figure;figure.clear()
        if self.manual_orbit is not None:
            ax,orbit=figure.subplots(2,1,height_ratios=(1.25,1))
            excluded=set(self.window.panels['dispersion'].options.excluded_bpms) | self.service.ignored_outside_bpms
            draw_manual_orbit(ax,self.manual_geometry,self.manual_orbit,excluded)
        else:
            ax,orbit=figure.subplots(2,1)
            self.draw_xsr(ax,self.plot_target,self.points,self.fits,[(a,xsr) for (_,a),xsr in self.samples.items()])
        if self.last_orbit is not None:
            event=self.last_orbit;g=self.manual_geometry or self.calibration or self.geometry
            if g is not None:
                indices=np.asarray(g['outside_indices'],int)
                names=np.asarray(g['bpm_names'])[indices]
                s=np.asarray(g['positions_m'])[indices]
                excluded=np.isin(names,list(self.service.ignored_outside_bpms))
                for axis,values,color in zip('XY',np.asarray(event['outside']).reshape(2,-1),('C0','C1')):
                    for bpm,value in zip(names,values):
                        if np.isfinite(value):self.last_bpm_values[bpm,axis]=value
                    shown=np.array([self.last_bpm_values.get((bpm,axis),np.nan) for bpm in names])
                    live=np.isfinite(values)
                    for mask,marker,ink,label in ((~excluded & live,'.',color,'Outside Δ'+axis),
                                                  (~excluded & ~live,'x',color,None),(excluded,'.','0.78',None)):
                        mask=mask & np.isfinite(shown)
                        if not mask.any():continue
                        line,=orbit.plot(s[mask],shown[mask],marker,color=ink,label=label)
                        self.orbit_markers.append((line,names[mask]))
                orbit.legend(fontsize=8)
            orbit.set_title(f"a={event['amplitude_mm']:+.3f} mm / max {event['outside_max_mm']:.4f} mm / RMS {event['outside_rms_mm']:.4f} mm")
        orbit.axhline(self.leak.value()/1000,color='gray',ls=':');orbit.axhline(-self.leak.value()/1000,color='gray',ls=':')
        orbit.set(xlabel='Outside BPM s [m]',ylabel='COD change [mm]');orbit.grid(alpha=.2)
        self.plot.canvas.draw_idle()


class QMDispersionPanel(CorrectionTool):
    plot_type=DispersionPlot
    matrix_activity=pyqtSignal(object)
    def __init__(self,window):
        super().__init__(window);self.service=DispersionService(window.backend,window.service.cancel)
        self.tempfiles_directory=OP_TEMPFILES_DIRECTORY
        self.plot.dispersion_plane='x'
        self.table.setMaximumHeight(16777215)
        self.result_splitter=plot_and_results(self.plot,self.table)
        self.right.addWidget(self.result_splitter,1)
        self.matrix_progress=MatrixProgress()
        self.matrix_activity.connect(self.matrix_progress.show_activity)
        self.service.reader.matrix_activity=self.matrix_activity.emit
        self.right.insertWidget(0,self.matrix_progress)
        defaults=DispersionOptions()
        self.controls.setSpacing(6)
        self.splitter.setSizes([380,900]);self.splitter.setStretchFactor(0,0);self.splitter.setStretchFactor(1,1)
        self.splitter.widget(0).setMinimumWidth(340)
        def section(title):
            box=QGroupBox(title);form=QFormLayout(box)
            form.setVerticalSpacing(5);self.form.addRow(box);return form
        measurement=section('Measurement')
        self.rf=control(measurement,'RF span [kHz]',defaults.frequency_change_khz,.01,10.)
        self.target_snr=control(measurement,'Target S/N',defaults.target_snr,1.,100.,1)
        self.probe=control(measurement,'Fallback probe [A]',defaults.probe_A,.01,3.,2);self.probe.setSingleStep(.01)
        self.probe.setToolTip('Used for a QM without an individual starting width.')
        correction=section('Correction')
        self.step=control(correction,'Max change / Apply [A]',defaults.step_A,.01,np.finfo(float).max,2)
        self.step.setSingleStep(.01)
        self.step.setToolTip('Maximum absolute current change per Apply. Absolute current limits come from parameter A/B.')
        self.selection=QComboBox();self.selection.addItem('SVD — all QMs','all');self.selection.addItem('Greedy — select QMs','greedy')
        correction.addRow('Solver',self.selection)
        self.coil=QComboBox();self.coil.addItem('Trim','trim');self.coil.addItem('Main','main')
        correction.addRow('QM coil',self.coil)
        self.coil_matrices={}
        self.active_coil='trim'
        self.matrix=None;self.matrix_path=None;self.observation=None
        self.coil_exclusions={'trim':', '.join(defaults.fixed_actuators),'main':''}
        self.maximum=control(correction,'Maximum QMs',defaults.maximum,1,16,0)
        correction.setRowVisible(self.maximum,False)
        self.excluded=QLineEdit(', '.join(defaults.fixed_actuators));correction.addRow('Exclude QMs',self.excluded)
        self.dispersion_weight=control(correction,'Straight dispersion weight',defaults.dispersion_weight,0.,1000.,4)
        self.orbit_weight=control(correction,'COD change weight',defaults.orbit_weight,0.,1000.,4)
        self.orbit_weight.setToolTip('COD X/Y change at MB19R, MB22R–MB24R, MB65R and MB66R.')
        self.arc_weight=control(correction,'Arc dispersion RMS weight',defaults.arc_weight,0.,1000.,4)
        for field in (self.dispersion_weight,self.orbit_weight,self.arc_weight):field.setSingleStep(.01)
        self.arc_weight.setToolTip('Zero disables the arc target. Recalculate fits the changed weights using the same measurements.')
        self.arc_parity=QComboBox()
        self.arc_parity.addItem('Odd MB numbers','odd');self.arc_parity.addItem('Even MB numbers','even')
        correction.addRow('Arc BPMs',self.arc_parity)
        self.arc_parity.currentIndexChanged.connect(self.invalidate)
        self.ridge=control(correction,'Regularization',defaults.regularization,0.,1.,4)
        self.ridge.setToolTip('Larger values reduce correction from weak responses.')
        def button_row(items):
            row=QHBoxLayout();self.buttons.addLayout(row);buttons=[]
            for label,slot in items:
                button=QPushButton(label);button.setMinimumHeight(32);button.clicked.connect(slot)
                row.addWidget(button);buttons.append(button)
            return buttons
        self.calc_button,self.load_button=button_row([
            ('Measure QM matrix',self.calculate),('Select matrix…',self.load_scan)])
        self.matrix_label=QLabel('No matrix selected');self.matrix_label.setWordWrap(True)
        self.buttons.addWidget(self.matrix_label)
        self.update_dispersion_button,self.recalculate_button=button_row([
            ('Update dispersion',self.update_dispersion),('Recalculate',self.recalculate)])
        self.controls.removeItem(self.buttons)
        self.controls.insertLayout(0,self.buttons)
        self.set_button,self.reset_button=button_row([
            ('Apply',self.apply),('Restore original QM / RF',self.reset)])
        self.set_button.setProperty('applyAction',True)
        for action in (self.calc_button,self.recalculate_button,self.set_button):action.setProperty('primary',True)
        self.bpm_button=QPushButton('Select BPMs…')
        self.bpm_button.clicked.connect(lambda:self.window.open_tool('selection'))
        correction.addRow(self.bpm_button)
        for button in (self.set_button,self.recalculate_button,self.reset_button):button.setEnabled(False)
        self.controls.removeWidget(self.save_button)
        storage=QGroupBox('Data');storage_layout=QVBoxLayout(storage)
        self.autosave_directory=DRTUNING_DIRECTORY/datetime.now().strftime('%Y')
        self.save_directory=QLabel(str(self.autosave_directory));self.save_directory.setWordWrap(True)
        self.save_directory.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
        self.save_directory.setToolTip(str(self.autosave_directory))
        storage_layout.addWidget(self.save_directory)
        self.save_status=QLabel('Measurements and applied results save automatically.');self.save_status.setWordWrap(True)
        self.save_status.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
        storage_layout.addWidget(self.save_status)
        self.resume_button=QPushButton('Resume interrupted scan…')
        self.resume_button.clicked.connect(self.resume_interrupted)
        storage_layout.addWidget(self.resume_button)
        row=QHBoxLayout();storage_layout.addLayout(row)
        self.folder_button=QPushButton('Change folder…');self.folder_button.clicked.connect(self.choose_autosave_directory)
        row.addWidget(self.folder_button);row.addWidget(self.save_button)
        self.controls.insertWidget(self.controls.count()-1,storage)
        self.status.setText('Ready to measure.')
        self.status.setStyleSheet('padding: 6px; font-weight: 600;')
        self.table.setMaximumHeight(260)
        self.show_initial_probes()
        self.coil.currentIndexChanged.connect(self.change_coil)
        for w in (self.maximum,self.probe,self.step,self.target_snr,self.rf,self.ridge,self.dispersion_weight,self.orbit_weight,self.arc_weight):
            w.setMaximumWidth(105);w.valueChanged.connect(self.invalidate)
        self.selection.currentIndexChanged.connect(lambda _:correction.setRowVisible(self.maximum,self.selection.currentData()=='greedy'))
        self.selection.currentIndexChanged.connect(self.invalidate)
        self.excluded.textChanged.connect(self.invalidate)
    def show_initial_probes(self):
        opt=self.options()
        self.set_table(['QM '+opt.coil,'Initial probe [A]'],[(n,f'{QM_PROBE_PRESETS_A.get(n,opt.probe_A):.2f}')
                       for n in opt.actuators()])
    def change_coil(self):
        self.matrix_progress.hide()
        self.coil_exclusions[self.active_coil]=self.excluded.text()
        self.active_coil=self.coil.currentData()
        self.observation=None;self.matrix=None;self.matrix_path=None;self.matrix_label.setText('No matrix selected')
        self.excluded.setText(self.coil_exclusions[self.active_coil])
        if self.result and self.result['options'].get('coil','trim')==self.active_coil and self.result.get('scan_state',{}).get('status')!='complete':
            self.display(self.result)
        elif self.active_coil in self.coil_matrices:
            self.select_matrix(*self.coil_matrices[self.active_coil])
        else:
            self.result=None;self.plot.clear_data();self.show_initial_probes()
            for button in (self.set_button,self.recalculate_button,self.reset_button,self.save_button):
                button.setEnabled(False)
            self.status.setText(f'{self.coil.currentText()} selected. Run CALC to measure the response.')
    def invalidate(self,*_):
        self.plot.set_excluded(self.window.panels['dispersion'].options.excluded_bpms)
        self.set_button.setEnabled(False)
        if self.result is None or self.result['options'].get('coil','trim')!=self.active_coil:
            self.show_initial_probes();return
        if 'response' in self.result:
            self.status.setText('Selection / options changed. Recalculate from measured response before Apply.\n'
                                'Changing RF settings or QM selection requires a new CALC.')
    def proposal_matches_options(self,data):
        saved=asdict(DispersionOptions.from_saved(data['options']));current=asdict(self.options())
        for key in ('excluded_bpms','fixed_actuators'):
            saved[key]=sorted(saved.get(key,()));current[key]=sorted(current[key])
        return saved==current
    def choose_autosave_directory(self):
        path=QFileDialog.getExistingDirectory(self,'Automatic save folder',str(self.autosave_directory))
        if path:
            if Path(path).resolve().is_relative_to(self.tempfiles_directory.resolve()):
                self.save_status.setText('Choose a data folder for QM measurements. The tempfiles folder is for plots.')
                return
            self.autosave_directory=Path(path);self.save_directory.setText(path);self.save_directory.setToolTip(path)
            self.save_status.setText('Save folder updated.')
    def qm_save_path(self,coil,*,checkpoint=False,stamp=None):
        stamp=stamp or datetime.now().astimezone()
        prefix='qm_scan' if checkpoint else 'qm_dispersion'
        suffix='.checkpoint.json' if checkpoint else '.json'
        return Path(self.autosave_directory)/f'{prefix}_{coil}_{stamp:%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}{suffix}'
    def suggested_save_path(self,data):
        return self.qm_save_path(data['options'].get('coil','trim'))
    def load_scan(self):
        path,_=QFileDialog.getOpenFileName(self,'Select measured QM matrix',str(self.autosave_directory),QM_FILES)
        if not path:return
        read=self.matrix_reader()
        self.window.start(lambda _:read(path),lambda data:self.select_matrix(data,path),label='Load measured QM matrix')

    def matrix_reader(self):
        opt=self.options()
        existing={**self.coil_exclusions,self.active_coil:self.excluded.text()}
        shared=set(self.window.panels['dispersion'].options.fixed_actuators)
        def read_matrix(path):
            with Path(path).open(encoding='utf-8') as stream:data=self.service.matrix_from_scan(json.load(stream))
            if (data['backend_id']!=self.window.backend.identity or data['names']!=list(self.window.backend.bpm_names)
                    or data['profile_signature']!=self.service.profile_signature()):
                raise ValueError('Machine, BPM order or hardware profile differs from the matrix')
            if data.get('restoration_error'):raise ValueError('Unresolved restoration error in the matrix')
            coil=data['acquisition_options'].get('coil','trim')
            # Match the columns actually present. Preserve the current solver controls.
            available=set(data['actuators'])
            missing=set(DispersionOptions(coil=coil,fixed_actuators=()).actuators())-available
            exclusions=sorted(missing|{n.strip() for n in existing[coil].split(',') if n.strip()})
            opt.coil=coil
            opt.fixed_actuators=tuple(shared|set(exclusions))
            self.service.check_reuse_options(data,opt,current_beam=True)
            return data
        return read_matrix

    def select_matrix(self,data,path):
        coil=data['acquisition_options'].get('coil','trim')
        self.coil_matrices[coil]=(data,path)
        if self.active_coil!=coil:
            self.coil.setCurrentIndex(self.coil.findData(coil))
            return
        self.matrix=data;self.matrix_path=path;self.result=None
        self.matrix_label.setText(matrix_caption(data,'QM '+coil,path,self.observation))
        self.plot.clear_data()
        if self.observation is not None and 'names' in self.observation:self.plot.correction(self.observation)
        self.set_table(['QM '+coil,'Measured column'],[(n,'Skipped' if rb.get('skipped') else 'Available') for n,rb in zip(data['actuators'],data['probe_readbacks'])])
        for button in (self.set_button,self.reset_button,self.save_button):button.setEnabled(False)
        self.recalculate_button.setEnabled(True)
        self.status.setText('Matrix selected. Recalculate for the current beam.')


    def update_dispersion(self):
        opt=self.options();self.observation=None
        self.set_button.setEnabled(False)
        def done(result):
            obs,path=result
            self.window.log(f"Saved horizontal dispersion: {path}")
            self.observation=obs
            self.matrix_label.setText(matrix_caption(self.matrix,'QM '+self.active_coil,self.matrix_path,obs))
            self.plot.correction(obs);self.table.setRowCount(0);self.save_button.setEnabled(False)
            self.status.setText('Dispersion measured '+local_time(obs['measured_at']))
            self.export_plot('measured')
        self.window.start(lambda p:measure_and_archive(self.service.reader,opt,'horizontal',self.autosave_directory,
            lambda:self.service.measure_current_dispersion(opt),on_trouble=self.window.wait_for_measurement_decision),
            done,label='Measure QM dispersion')

    def resume_interrupted(self):
        if self.result and self.result.get('scan_state',{}).get('status') in ('interrupted','probing','running'):
            self.resume_scan()
        else:
            if self.load_interrupted_checkpoint():self.resume_scan()

    def load_interrupted_checkpoint(self):
        path,_=QFileDialog.getOpenFileName(self,'Load QM scan checkpoint',str(self.autosave_directory),'QM checkpoint (*.checkpoint.json)')
        if not path:return
        try:
            data=self.service.validate_checkpoint(load_checkpoint(path))
            if data['scan_state']['status']=='complete':raise ValueError('Use Select matrix for a completed scan')
            saved=data['options'];self.coil.setCurrentIndex(self.coil.findData(saved.get('coil','trim')))
            shared=set(self.window.panels['dispersion'].options.fixed_actuators)
            self.excluded.setText(', '.join(n for n in saved['fixed_actuators'] if n not in shared))
            self.service.restore_width_cache(data);self.service.last_result=data;self.display(data)
            self.save_status.setText('Loaded: '+Path(path).name)
            self.matrix=None;self.matrix_path=None;self.observation=None
            self.matrix_label.setText('Interrupted scan')
            self.window.log('Loaded QM scan: '+path)
            return True
        except Exception as exc:self.window.error(str(exc))
    def resume_scan(self):
        if self.result is None:return
        data=self.result;opt=self.options();path=self.qm_save_path(opt.coil,checkpoint=True);self.set_button.setEnabled(False)
        self.measure_qm_scan(opt,path,data)
    def export_plot(self,stage):
        save_dispersion_png(self,f'qm_dispersion_{self.active_coil}_{stage}')

    def matrix_measured(self,data):
        self.display(data)
        self.coil_matrices[self.active_coil]=(self.service.matrix_from_scan(data),self.matrix_path)
        self.export_plot('matrix')

    def applied(self,data):
        self.display(data)
        self.export_plot('applied')
        # File errors must never roll back an already verified machine correction.
        try:
            stamp=datetime.now().astimezone()
            dest=self.qm_save_path(data['options'].get('coil','trim'),stamp=stamp)
            dest.parent.mkdir(parents=True,exist_ok=True)
            data['autosave']=dict(saved_at=stamp.isoformat(),json=str(dest),plot=str(dest.with_suffix('.png')))
            dest.write_text(json.dumps(serial(data),indent=2,allow_nan=False),encoding='utf-8')
            self.plot.save(dest.with_suffix('.png'))
            self.save_status.setText('Auto-saved JSON + PNG:\n'+dest.name)
            self.window.log('QM Apply auto-saved: '+str(dest)+' and '+str(dest.with_suffix('.png')))
        except Exception as exc:
            message='QM SET remains applied. Automatic save failed: '+str(exc)+'\nUse Save data + plot to retry.'
            self.save_status.setText(message);self.window.log(message)
    def options(self):
        shared=self.window.panels['dispersion'].options
        fixed=set(shared.fixed_actuators)|{n.strip() for n in self.excluded.text().split(',') if n.strip()}
        if self.matrix is not None and self.matrix.get('matrix_only'):
            fixed.update(set(DispersionOptions(coil=self.active_coil,fixed_actuators=()).actuators())-set(self.matrix['actuators']))
        return DispersionOptions(coil=self.coil.currentData(),probe_A=self.probe.value(),step_A=self.step.value(),frequency_change_khz=self.rf.value(),
            use_probe_presets=True,adaptive_probe=True,reuse_probe_widths=True,characterize_first_scan=False,
            target_snr=self.target_snr.value(),
            momentum_compaction=shared.momentum_compaction,measure_tunes=False,constrain_cod=False,
            dispersion_weight=self.dispersion_weight.value(),orbit_weight=self.orbit_weight.value(),
            arc_weight=self.arc_weight.value(),arc_parity=self.arc_parity.currentData(),
            regularization=self.ridge.value(),selection=self.selection.currentData(),maximum=int(self.maximum.value()),
            excluded_bpms=shared.excluded_bpms,fixed_actuators=tuple(sorted(fixed)))
    def calculate(self):
        self.matrix=None;self.matrix_path=None;self.observation=None;self.matrix_label.setText('Measuring matrix…')
        opt=self.options();path=self.qm_save_path(opt.coil,checkpoint=True);self.set_button.setEnabled(False)
        self.measure_qm_scan(opt,path)
    def measure_qm_scan(self,opt,path,saved=None):
        def work(progress):
            current=saved
            while True:
                try:
                    if current is None:
                        return self.service.calculate(opt,progress,self.update.emit,checkpoint_path=path,group_rf=True)
                    return self.service.resume(current,opt,progress,self.update.emit,checkpoint_path=path)
                except Cancelled:
                    raise
                except (ValueError,RuntimeError,OSError) as exc:
                    self.window.wait_for_measurement_decision(f'QM dispersion: {exc}  |  Checkpoint: {path}')
                    if path.is_file():current=load_checkpoint(path)
        self.run(work,self.matrix_measured,'QM dispersion' if saved is None else 'Resume QM scan')
    def recalculate(self):
        data=self.matrix
        if data is None:return
        opt=self.options();obs=self.observation
        self.set_button.setEnabled(False)
        keep_iterations=data is self.result
        def done(result):
            self.display(result)
            self.export_plot('recalculated')
        self.window.start(lambda p:self.service.reuse_on_current_beam(data,opt,p,observation=obs,keep_iterations=keep_iterations),done,
                          label='Recalculate QM correction')

    def apply(self):
        if self.result is None:return
        if not self.proposal_matches_options(self.result):
            self.invalidate();self.window.error('Selection / options changed; recalculate before Apply');return
        if not self.set_button.isEnabled():return
        data=self.result;self.set_button.setEnabled(False)
        self.run(lambda p:self.service.apply(data,p,self.update.emit),self.applied,'Apply QM correction')
    def reset(self):
        if self.result is None:return
        data=self.result
        def done(_):self.display(data);self.set_button.setEnabled(False);self.status.setText('Original QM / RF settings restored. Resume, recalculate or CALC again.')
        self.run(lambda _:self.service.reset(data),done,'Restore QM currents')
    def on_update(self,event):
        if event['kind']=='checkpoint':
            self.save_status.setText(f"Scan checkpoint: {event['completed']}/{event['total']} saved; {event.get('skipped',0)} skipped")
            return
        if event.get('data') is not None:self.display(event['data'])
        if event['kind']=='failure':self.set_button.setEnabled(False)
    def display(self,data):
        if data['options'].get('coil','trim')!=self.active_coil:return
        self.result=data;self.save_button.setEnabled(True)
        self.plot.correction(data)
        valid=np.asarray(data['valid'],bool)
        if 'delta' in data:
            rows=[]
            for i,(n,c,d) in enumerate(zip(data['actuators'],data['centers'],data['delta'])):
                q=data.get('probe_quality',[]);q=q[i] if i<len(q) else None
                quality=probe_quality_text(q)
                snr=('Not measured' if q.get('skipped') else f"{q['snr']:.3g}" if q['snr'] is not None else 'No measured scatter') if q else ''
                estimate=data.get('successful_probe_widths',{}).get(n,{}).get('width_A')
                rows.append((n,f'{c:.5f}',f'{d:+.5f}',f'{c+d:.5f}',quality,snr,f'{estimate:.2f}' if estimate is not None else ''))
            self.set_table(['QM '+self.active_coil,'Before [A]','Delta [A]','Proposed [A]','Response / target [µm]','S/N','Next probe [A]'],rows)
            self.set_button.setEnabled(bool(not data.get('applied') and not data.get('error') and
                                       self.proposal_matches_options(data) and np.any(abs(np.asarray(data['delta']))>1.e-12)))
            if data.get('applied'):message='Applied. Dispersion remeasured. Recalculate for the next iteration.'
            elif not self.proposal_matches_options(data):message='Settings changed. Recalculate before Apply.'
            elif not np.any(abs(np.asarray(data['delta']))>1.e-12):message='No correction proposed.'
            elif data.get('baseline_measured_at') and not data.get('iteration_index'):
                stamp=datetime.fromisoformat(data['baseline_measured_at']).astimezone()
                message=f'Current beam measured {stamp:%Y-%m-%d %H:%M:%S}. Ready to apply.'
            else:message=f"Ready to apply (iteration {data.get('iteration_index',0)+1})."
            self.status.setText(message+f'\nFit BPMs: {valid.sum()} / {len(valid)}')
        else:
            self.set_button.setEnabled(False)
            state=data.get('scan_state',{});done=len(data['rf_results']) if 'rf_results' in data else state.get('completed',0)
            self.status.setText(f"Measured: {done}/{len(data['actuators'])} QMs.")
            qualities=dict(zip(data['actuators'],data.get('probe_quality',[])))
            qualities.update({n:r['quality'] for n,r in data.get('rf_results',{}).items()})
            estimates=data.get('successful_probe_widths',{})
            self.set_table(['QM '+self.active_coil,'Scan','Response / target [µm]','Next probe [A]'],
                [(n,('Skipped' if qualities[n].get('skipped') else 'Complete') if n in qualities else 'Pending',
                  probe_quality_text(qualities.get(n)),
                  f"{estimates[n]['width_A']:.2f}" if n in estimates else '')
                 for n in data['actuators']])
        self.arc_parity.setToolTip(', '.join(data.get('arc_bpms',[])))
        if data.get('error'):
            self.status.setText(('Baseline restored.' if data.get('restored') else 'Operation failed; inspect restoration log.')+'\n'+data['error'])
        elif data.get('proposal_unavailable_reason'):self.status.setText('S/N below target. Run CALC to remeasure.')
        if data.get('skipped_qms'):
            self.status.setText(self.status.text()+'\nSkipped QM: '+', '.join(r['magnet'] for r in data['skipped_qms']))
        state=data.get('scan_state',{})
        if state.get('status')=='complete' and 'response' in data:
            if not data.get('response_reused') and self.matrix is not data:self.matrix_path=data.get('checkpoint_file')
            self.matrix=data
            self.observation=observation_from_result(data)
            self.matrix_label.setText(matrix_caption(data,'QM '+self.active_coil,self.matrix_path,self.observation))
        self.reset_button.setEnabled(bool(data.get('applied') or data.get('iteration_origin') or data.get('error') or state.get('active_magnet')))
        self.recalculate_button.setEnabled('response' in data and not data.get('restoration_error') and
                                           (not data.get('error') or bool(data.get('restored'))))
