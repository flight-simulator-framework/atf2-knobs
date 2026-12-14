"""Operator panel for the 68 absolute skew trim current targets."""
from hashlib import sha256
from datetime import datetime
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QStandardPaths, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QLabel, QProgressBar, QTabWidget, QTableWidgetItem, QVBoxLayout, QWidget

from Knobs.data_paths import DRTUNING_DIRECTORY
from .beamtime_agent_gui import line, table
from .presentation import button
from .qm_checkpoint import SaveAndEnd,save_checkpoint
from .skew_coil_scan_gui import SkewCoilScanPanel
from .sf_cross_gui import SFCrossPanel
from .skew_targets import COILS, DEC11_JOINT_FOUR_PM, DEC11_HALF_DIAGNOSTICS, TRIAL_LABELS, operate, replay_value, stage_delta, trial_model, vector
from .skew_diagnostics import ITEMS, LABELS, REFIT_ITEMS, REFIT_SCOPE, REFIT_STAGES, STAGES, diagnostic_steps, measure_package, steerers

from .skew_validation import STEPS as VALIDATION_STEPS, run_validation

DIAGNOSTIC_STAGE_LABELS = {'A': 'Before test', 'B': 'Test currents', 'A2': 'After return'}

def diagnostic_stage_label(stage):
    if '.' in stage:
        cycle, phase = stage.split('.')
        return f"{cycle} · " + {'A':'Start', 'B':'50%', 'A2':'Return'}[phase]
    return DIAGNOSTIC_STAGE_LABELS[stage]


class SkewTargetsPanel(QWidget):
    diagnostic_update=pyqtSignal(str,str,str)
    validation_update=pyqtSignal(str,str)
    beta_measured=pyqtSignal(object)
    exclusion_log=pyqtSignal(str)
    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.beta_measured.connect(lambda result:owner.qmod.show_batch(result,update_magnets=False))
        self.exclusion_log.connect(owner.log)
        backend=owner.backend
        coils={n.removeprefix('dr:').removesuffix('$SKEW') for n in backend.skews}
        mapping=getattr(backend,'mapping',{})
        self.current_control_available=(backend.unit('skews')=='A' and coils==set(COILS)
                                        and all({'read','set'}<=mapping.get(n,{}).keys() for n in backend.skews))
        self.current = self.readings = self.origin = None
        self.trial_anchor = None
        key = sha256(owner.backend.identity.encode()).hexdigest()[:16]
        root = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation)
        self.path = Path(root) / 'ATF' / 'DRTuning' / f'skew68-start-{key}.json'
        pages = QTabWidget()
        QVBoxLayout(self).addWidget(pages)
        settings = QWidget()
        pages.addTab(settings, 'Current settings and diagnostics')
        self.sf_cross = SFCrossPanel(self)
        pages.addTab(self.sf_cross, 'Cross response / SF calibration')
        self.single_scan = SkewCoilScanPanel(self)
        pages.addTab(self.single_scan, 'Single-coil scan')
        layout = QVBoxLayout(settings)
        self.optics = QComboBox()
        for key,label in TRIAL_LABELS.items():
            self.optics.addItem(label,key)
        self.choice = QComboBox()
        self.choice.addItem('50% (half amplitude)', 'half')
        self.choice.addItem('100% (full amplitude)', 'full')
        form = QFormLayout()
        form.addRow('Reference optics', self.optics)
        form.addRow('Target currents', self.choice)
        layout.addLayout(form)
        self.grid = table(['Supply', 'Baseline set [A]', 'Current set [A]', 'Readback [A]', 'Change from start [A]', 'Target [A]'])
        layout.addWidget(self.grid, 1)
        self.grid.setRowCount(len(COILS))
        self.note = QLabel()
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        buttons = [('Read currents', 'read'), ('Current set', 'apply'), ('Restore starting currents', 'restore')]
        self.actions = {mode: button(title, lambda mode=mode: self.perform(mode))
                        for title, mode in buttons}
        layout.addLayout(line(*self.actions.values()))
        self.diagnostics=QWidget()
        dl=QVBoxLayout(self.diagnostics)
        self.diagnostic_scope=QComboBox()
        self.diagnostic_scope.addItem('1. Beam and optics checks (~2–4 min)', 'core')
        self.diagnostic_scope.addItem('2. Add H/V steerer responses (~4–7 min)', 'coupling')
        self.diagnostic_scope.addItem('3. Full diagnostics including dispersion (~6–10 min)', 'full')
        scope_form=QFormLayout()
        scope_form.addRow('Diagnostic scope',self.diagnostic_scope)
        self.include_beta=QCheckBox('Measure beta with XSR preset trims before the test')
        self.include_beta.setEnabled(owner.qmod.guarded_scan)
        scope_form.addRow(self.include_beta)
        self.probe_peak = QDoubleSpinBox()
        self.probe_peak.setDecimals(2)
        self.probe_peak.setRange(.02,10.)
        self.probe_peak.setValue(.20)
        self.probe_peak.setSingleStep(.02)
        self.probe_peak.setSuffix(' A')
        self.validation_button = button('Fit two skew directions and validate a third', self.validate_directions, primary=True)
        self.validation_button.setToolTip('Measure baseline and signed probes, predict a held-out mixture, then restore the starting currents.')
        dl.addLayout(line(self.validation_button,QLabel('Peak probe'),self.probe_peak))
        self.validation_summary = QLabel()
        self.validation_summary.setWordWrap(True)
        dl.addWidget(self.validation_summary)
        self.validation_update.connect(self.show_validation_progress)
        dl.addLayout(scope_form)
        self.diagnose_button=button('Measure diagnostics and restore currents',self.diagnose)
        dl.addLayout(line(self.diagnose_button,button('Open beta results…',self.open_beta_results)))
        self.repeat_button = button('Measure 4 pm half amplitude twice and restore', lambda:self.diagnose(repeat_half=True), primary=True)
        dl.addWidget(self.repeat_button)
        self.diagnostic_table=table(['Measurement', *(DIAGNOSTIC_STAGE_LABELS[s] for s in STAGES)])
        self.diagnostic_table.setRowCount(len(ITEMS))
        dl.addWidget(self.diagnostic_table)
        self.diagnostic_progress=QProgressBar()
        self.diagnostic_progress.setFormat('%v / %m measurements')
        dl.addWidget(self.diagnostic_progress)
        layout.addWidget(self.diagnostics,1)
        self.diagnostic_scope.currentIndexChanged.connect(lambda _:self.reset_diagnostics(self.diagnostic_steerers()))
        self.include_beta.toggled.connect(lambda _:self.reset_diagnostics(self.diagnostic_steerers()))
        self.diagnostic_update.connect(self.update_diagnostic)
        self.optics.setCurrentIndex(self.optics.findData(DEC11_JOINT_FOUR_PM))
        self.optics.currentIndexChanged.connect(self.change_optics)
        self.choice.currentIndexChanged.connect(self.show_values)
        self.change_optics()

    def change_optics(self,*_):
        self.proposal=trial_model(self.optics.currentData())
        self.current=self.readings=self.trial_anchor=self.trial_plan=None
        self.choice.setCurrentIndex(self.choice.findData('half'))
        self.reset_diagnostics(self.diagnostic_steerers())
        self.show_values()

    def trial_fraction(self):
        return .5 if self.choice.currentData()=='half' else 1.

    def trial_delta(self):
        return stage_delta(self.trial_plan or self.proposal, self.trial_fraction())

    def goal(self):
        base=self.trial_anchor if self.trial_anchor is not None else vector(self.proposal['baseline_A'])
        values=base+self.trial_delta()
        if self.current is not None and self.trial_plan:
            held=np.isin(COILS,self.trial_plan.get('excluded_coils', []))
            values[held]=self.current[held]
        return values

    def show_values(self):
        goal=self.goal()
        step=goal-self.trial_anchor if self.trial_anchor is not None else self.trial_delta()
        for i, name in enumerate(COILS):
            self.grid.setItem(i, 0, QTableWidgetItem(name))
            for j, values in enumerate((self.trial_anchor, self.current, self.readings, step, goal), 1):
                self.grid.setItem(i, j, QTableWidgetItem('—' if values is None else f'{values[i]:+.4f}'))
        mismatch_count = 0
        if self.current is not None and self.readings is not None and self.current_control_available:
            tolerance = float(self.owner.backend.profile['current_tolerance_A'])
            diff = self.readings - self.current
            for row in np.flatnonzero(abs(diff) > tolerance):
                mismatch_count += 1
                item = self.grid.item(int(row), 3)
                item.setBackground(QColor('#ffe0ae'))
                item.setForeground(QColor('#332100'))
                item.setToolTip(f'{COILS[row]}: readback minus setpoint = {diff[row]:+.5f} A (tolerance ±{tolerance:g} A)')
        available = self.current_control_available
        for action in self.actions.values():
            action.setEnabled(available)
        self.actions['apply'].setEnabled(available and self.trial_anchor is not None)
        self.validation_button.setEnabled(available)
        self.diagnose_button.setEnabled(available)
        self.repeat_button.setVisible(self.optics.currentData() in DEC11_HALF_DIAGNOSTICS)
        self.repeat_button.setEnabled(available)
        self.actions['restore'].setEnabled(available and self.path.exists())
        if not available:
            message = 'This interface does not support supply currents in amperes.'
        elif self.trial_anchor is None:
            message='Showing the model baseline and offsets. Select Read currents to calculate current targets.'
        elif self.current is None:
            message = 'Select Read currents to preview changes. Starting currents are saved before the first change.'
        else:
            distance = np.max(abs(goal-self.current))
            message = f'Maximum distance to target: {distance:.4f} A.'
        proposal=self.proposal
        fraction=self.trial_fraction()
        if self.trial_plan:
            cal=self.trial_plan['calibration_per_m_per_A']
            scale=self.trial_plan['field_scale']
            message+=f" Live calibration: SD {cal['SD']:+.6g} / SF {cal['SF']:+.6g} m⁻¹/A. Full amplitude uses this fraction of the model field change: {scale:.1%}."
            fraction*=scale
        held=(self.trial_plan or {}).get('excluded_coils', [])
        if held:message+=' Excluded from trial: '+', '.join(held)+'.'
        if not held:
            if 'priority_models' in proposal:
                curves = proposal['model_replays']
                priority = set(proposal['priority_models'])
                groups = [('XSR-matched 5', [curves[n] for n in priority]),
                          ('Other 47', [curve for n, curve in curves.items() if n not in priority])]
                if fraction not in (0., .5, 1.):
                    message += ' Predictions interpolated between saved stages.'
            else:
                fits = (proposal['model_replays'].values() if 'model_replays' in proposal
                        else (proposal['replay'], proposal['matching_section_replay']))
                groups = [('Model predictions', fits)]
            for label, curves in groups:
                def span(key, digits):
                    values = [replay_value(curve, fraction, key) for curve in curves]
                    return f'{min(values):.{digits}f} to {max(values):.{digits}f}'
                message += (f"\n{label}: XSR {span('xsr_um',2)} µm, vertical emittance "
                            f"{span('emittance_pm_rad',2)} pm, MB79R ΔY {span('mb79r_delta_y_um',1)} µm from start.")
        if mismatch_count:
            message += f' Readback differs by more than ±{tolerance:g} A on {mismatch_count} supplies (orange).'
        if self.current is not None and self.readings is not None:
            dropped=(self.current!=0)&(self.readings==0)
            if dropped.any():
                message+=f' {int(dropped.sum())} nonzero settings have zero current. Apply retries affected trims up to five times.'
        if self.path.exists():
            message += f' Starting currents for restoration: {self.path}'
        self.note.setText(message)

    def log_warning(self,event):
        rows=event['warnings']
        details=', '.join(f"{r['coil']} {r['difference_A']:+.4f} A" for r in rows)
        self.exclusion_log.emit(f"Current readback warning: {details}. Log: {self.path.with_suffix('.readback-warnings.jsonl')}")

    def log_exclusions(self,event):
        rows=event['excluded']
        details=', '.join(f"{r['coil']} (expected setpoint {r['expected_set_A']:+.4f}, confirmed {r['set_A']:+.4f} A)" for r in rows)
        self.exclusion_log.emit(f"Excluded {len(rows)} supplies from the skew operation: {details}. Log: {self.path.with_suffix('.exclusions.jsonl')}")

    def diagnostic_steerers(self):
        return steerers(self.owner.backend,self.owner.panels['orbit'].options.fixed_actuators)

    def open_beta_results(self):
        if self.owner.qmod.load():
            self.owner.tabs.setCurrentWidget(self.owner.qmod)

    def reset_diagnostics(self,magnets,scope=None):
        self.diagnostic_progress.setFormat('%v / %m measurements')
        self.diagnostic_table.horizontalHeader().setStretchLastSection(False)
        scope = scope or self.diagnostic_scope.currentData()
        repeat_half = scope == REFIT_SCOPE
        self.diagnostic_stages = REFIT_STAGES if repeat_half else STAGES
        self.diagnostic_items = REFIT_ITEMS if repeat_half else ITEMS
        steps=diagnostic_steps(scope,self.include_beta.isChecked())
        self.diagnostic_progress.setRange(0,len(steps))
        self.diagnostic_progress.setValue(0)
        self.diagnostic_table.setColumnCount(1+len(self.diagnostic_stages))
        self.diagnostic_table.setRowCount(len(self.diagnostic_items))
        self.diagnostic_table.setHorizontalHeaderLabels(['Measurement', *(diagnostic_stage_label(s) for s in self.diagnostic_stages)])
        for row,key in enumerate(self.diagnostic_items):
            title=LABELS[key]
            if repeat_half and key=='cod':title='MB79R vertical COD (10 updates)'
            if key in magnets:title+=f" ({magnets[key] or 'none'} ±0.05 A)"
            for col,value in enumerate([title]+['Pending' if (stage,key) in steps else '—' for stage in self.diagnostic_stages]):
                self.diagnostic_table.setItem(row,col,QTableWidgetItem(value))
        self.diagnostic_table.resizeColumnsToContents()

    def update_diagnostic(self,stage,key,message):
        item=self.diagnostic_table.item(self.diagnostic_items.index(key),self.diagnostic_stages.index(stage)+1)
        item.setText(message)
        item.setToolTip(message)
        if '\n' in message:
            self.diagnostic_table.resizeColumnToContents(item.column())
            self.diagnostic_table.resizeRowToContents(item.row())
        self.diagnostic_table.scrollToItem(item)
        if message.startswith('Complete') or message in ('Partially missing','Missing'):
            self.diagnostic_progress.setValue(self.diagnostic_progress.value()+1)

    def show_validation_progress(self,stage,message):
        if stage not in VALIDATION_STEPS:
            self.validation_summary.setText(stage+' · '+message)
            return
        i=VALIDATION_STEPS.index(stage)
        self.diagnostic_table.setItem(i,1,QTableWidgetItem(message))
        self.diagnostic_table.resizeRowToContents(i)
        self.diagnostic_table.scrollToItem(self.diagnostic_table.item(i,1))
        self.diagnostic_progress.setValue(i+int(message.startswith('Complete')))
        if stage=='Predict both signs' or (stage.startswith('Mixed') and message.startswith('Complete')):
            text=stage+' · '+message.splitlines()[0]
            if stage.startswith('Mixed'):text=self.validation_summary.text()+'\n'+text
            self.validation_summary.setText(text)

    def validate_directions(self):
        self.diagnostic_table.clearContents()
        self.diagnostic_table.setColumnCount(2)
        self.diagnostic_table.setHorizontalHeaderLabels(['Stage','Progress / measured − predicted'])
        self.diagnostic_table.setRowCount(len(VALIDATION_STEPS))
        for i,stage in enumerate(VALIDATION_STEPS):
            self.diagnostic_table.setItem(i,0,QTableWidgetItem(stage))
            self.diagnostic_table.setItem(i,1,QTableWidgetItem('Pending'))
        self.diagnostic_table.resizeColumnToContents(0)
        self.diagnostic_table.horizontalHeader().setStretchLastSection(True)
        self.diagnostic_progress.setRange(0,len(VALIDATION_STEPS))
        self.diagnostic_progress.setFormat('%v / %m stages')
        self.diagnostic_progress.setValue(0)
        self.validation_summary.setText('Prediction pending · two signed training directions')
        stamp=datetime.now()
        dest=DRTUNING_DIRECTORY/f'{stamp:%Y}'/f'skew_direction_validation_{stamp:%Y%m%d_%H%M%S_%f}.json'
        excluded=tuple(self.owner.panels['dispersion'].options.excluded_bpms)
        fixed=set(self.owner.panels['orbit'].options.fixed_actuators) | set(self.owner.panels['skew'].options.fixed_actuators)
        matrix=self.owner.coupling_panel.service.response_matrix
        peak=self.probe_peak.value()
        def work(progress):
            def update(stage,message):
                self.validation_update.emit(stage,message)
                if stage in VALIDATION_STEPS:
                    progress(int(100*(VALIDATION_STEPS.index(stage)+int(message.startswith('Complete')))/len(VALIDATION_STEPS)),
                             stage+' · '+message.splitlines()[0])
            try:
                return run_validation(self.owner.backend,self.path,dest,self.owner.service.cancel,fixed,excluded,matrix,peak,update)
            except Exception as exc:
                detail=f'{exc}\nPartial results: {dest}' if dest.exists() else str(exc)
                self.validation_update.emit('Interrupted',detail)
                raise
        self.owner.log('Skew validation file: '+str(dest))
        def done(record):
            self.note.setText(f'Starting currents restored. Saved to {dest}')
        self.owner.start(work,done,label='Skew direction validation',show_plot=False)

    def diagnose(self, *, repeat_half=False):
        backend=self.owner.backend
        proposal=self.optics.currentData()
        magnets=self.diagnostic_steerers()
        excluded=tuple(self.owner.panels['dispersion'].options.excluded_bpms)
        scope = REFIT_SCOPE if repeat_half else self.diagnostic_scope.currentData()
        self.reset_diagnostics(magnets,scope)
        stamp=datetime.now()
        prefix = 'skew_4pm_half_diagnostics' if repeat_half else 'skew_model_diagnostics'
        dest=DRTUNING_DIRECTORY/f'{stamp:%Y}'/f'{prefix}_{stamp:%Y%m%d_%H%M%S_%f}.json'
        self.note.setText(f'Starting diagnostics. Saving each measurement to {dest}')
        steps=diagnostic_steps(scope,self.include_beta.isChecked())
        beta_options=None
        if not repeat_half and self.include_beta.isChecked():
            from .qmod_reference import PRESETS
            panel=self.owner.qmod
            targets=[name for name in PRESETS if panel.enabled.get(name)]
            if not targets:
                self.owner.error('Enable at least one XSR preset trim in Q modulation.');return
            beta_options=dict(targets=targets,on_magnet=panel.magnet_finished.emit,**panel.beta_fit_options())
        def work(progress):
            cancel=self.owner.service.cancel
            def update(stage,key,message):
                self.diagnostic_update.emit(stage,key,message)
                if message=='Measuring':
                    index=steps.index((stage,key))
                    progress(int(100*index/len(steps)),f'{diagnostic_stage_label(stage)} · {LABELS[key]}')
            try:
                read=operate(backend,self.path,'read_trial',None,cancel.is_set,proposal=proposal)
                displayed_plan=read[4].copy()
                def log_excluded(event):
                    displayed_plan['excluded_coils']=[r['coil'] for r in event['excluded']]
                    self.log_exclusions(event)
                package=measure_package(backend,self.path,read[3],cancel,excluded,magnets,dest,update,scope=scope,plan=read[4],on_exclude=log_excluded,on_warning=self.log_warning,beta_options=beta_options,on_beta=self.beta_measured.emit,on_trouble=self.owner.wait_for_measurement_decision)
                return (package,displayed_plan),None
            except SaveAndEnd:
                raise
            except Exception as exc:
                return None,str(exc)
        def done(value):
            package,error=value
            if error:
                self.current=self.readings=self.trial_anchor=self.trial_plan=None
                self.show_values()
                self.note.setText('Diagnostics interrupted. '+error+(f' Partial results: {dest}' if dest.exists() else ''))
                self.owner.error(error)
                return
            (result,status),self.trial_plan=package
            self.current,self.readings,self.origin,self.trial_anchor=result[:4]
            self.show_values()
            message=('Diagnostics complete with missing readings. ' if status=='complete_with_missing' else 'Diagnostics complete. ')+f'Pre-test currents restored. Saved to {dest}'
            self.note.setText(message);self.owner.log(message)
        self.owner.log('Model diagnostics file: '+str(dest))
        self.owner.start(work,done,label='Skew model diagnostics',show_plot=False)

    def perform(self, mode):
        mode={'read':'read_trial','apply':'set_currents','restore':'restore'}[mode]
        proposal=self.optics.currentData()
        fraction=self.trial_fraction()
        goal=self.trial_delta() if mode=='set_currents' else None
        preview=self.trial_anchor
        plan=self.trial_plan
        self.current=self.readings=self.origin=None
        self.show_values()
        exclusions=[]
        def work(progress):
            def excluded(event):
                exclusions.append(event)
                self.log_exclusions(event)
            try:
                result=operate(self.owner.backend,self.path,mode,goal,self.owner.service.cancel.is_set,
                               proposal=proposal,preview_anchor=preview,preview_plan=plan,
                               on_exclude=excluded,on_warning=self.log_warning)
            except Exception as exc:
                return None,str(exc)
            if mode=='set_currents':
                stamp=datetime.now()
                destination=DRTUNING_DIRECTORY/f'{stamp:%Y}'/f'skew_current_set_{stamp:%Y%m%d_%H%M%S_%f}.json'
                try:
                    destination.parent.mkdir(parents=True,exist_ok=True)
                    save_checkpoint(destination,dict(schema='dr-skew-current-set-1',proposal=proposal,
                        machine=self.owner.backend.identity,coils=COILS,anchor_A=preview,fraction=fraction,
                        requested_delta_A=goal,calibrated_plan=plan,exclusion_events=exclusions,
                        final_settings_A=result[0],final_readbacks_A=result[1],outcome=result[4]))
                except OSError as exc:
                    return result,f'Currents set. Could not save the current record: {exc}'
            return result,None
        def done(result):
            values, error = result
            if values is not None:
                self.current, self.readings, self.origin = values[:3]
                self.trial_anchor=values[3] if len(values)>3 else None
            else:self.trial_anchor=None
            if mode=='read_trial' and values is not None:self.trial_plan=values[4]
            if self.trial_anchor is None:self.trial_plan=None
            if self.trial_plan and exclusions:
                self.trial_plan=dict(self.trial_plan,excluded_coils=[r['coil'] for r in exclusions[-1]['excluded']])
            self.show_values()
            if mode!='read_trial' and values is not None and len(values)>4:
                self.note.setText(values[4]);self.owner.log(values[4])
            if error:
                self.owner.error(error)
        action={'set_currents':'apply','read_trial':'read'}.get(mode,mode)
        self.owner.start(work, done, label=self.actions[action].text(), show_plot=False)
