"""Operator panel for the 68 absolute skew trim current targets."""
from hashlib import sha256
from datetime import datetime
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QStandardPaths, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QCheckBox, QComboBox, QFormLayout, QLabel, QProgressBar, QTableWidgetItem, QVBoxLayout, QWidget

from Knobs.data_paths import DRTUNING_DIRECTORY
from .beamtime_agent_gui import line, table
from .presentation import button
from .qm_checkpoint import SaveAndEnd,save_checkpoint
from .skew_targets import COILS, DEC11_JOINT_FOUR_PM, DEC11_HALF_DIAGNOSTICS, TRIAL_LABELS, next_step, operate, predicted_xsr, replay_value, stage_delta, target, trial_model, vector
from .skew_diagnostics import ITEMS, LABELS, REFIT_ITEMS, REFIT_SCOPE, REFIT_STAGES, STAGES, TrialOrbitMonitor, diagnostic_steps, measure_package, steerers, tune_snapshot

DIAGNOSTIC_STAGE_LABELS = {'A': 'Before test', 'B': 'Test currents', 'A2': 'After return'}

def diagnostic_stage_label(stage):
    if '.' in stage:
        cycle, phase = stage.split('.')
        return f"{cycle} · " + {'A':'Start', 'B':'50%', 'A2':'Return'}[phase]
    return DIAGNOSTIC_STAGE_LABELS[stage]


class SkewTargetsPanel(QWidget):
    diagnostic_update=pyqtSignal(str,str,str)
    trial_update=pyqtSignal(str)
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
        layout = QVBoxLayout(self)
        self.optics = QComboBox()
        self.optics.addItem('Nov 26 | SD1R.4 fixed bump +0.05 mm', '26-fixed-bump')
        self.optics.addItem('Nov 26 | evening', '26-evening')
        for key,label in TRIAL_LABELS.items():
            self.optics.addItem(label,key)
        self.choice = QComboBox()
        self.legacy_choices = [
                ('Three BPMs protected, half of small change', 'half'),
                ('Three BPMs protected, small change', 'protected-small_target_A'),
                ('Three BPMs protected, full current optimization', 'protected-full_target_A'),
                ('Previous solution, unconstrained COD', 'unprotected_target_A')]
        form = QFormLayout()
        form.addRow('Reference optics', self.optics)
        form.addRow('Target currents', self.choice)
        layout.addLayout(form)
        self.description = QLabel()
        self.description.setWordWrap(True)
        layout.addWidget(self.description)
        self.measurements = QLabel()
        self.measurements.setWordWrap(True)
        self.trial_update.connect(self.measurements.setText)
        layout.addWidget(self.measurements)
        self.grid = table(['Supply', 'Starting set [A]', 'Current set [A]', 'Readback [A]', 'Next step [A]', 'Target [A]'])
        layout.addWidget(self.grid, 1)
        self.grid.setRowCount(len(COILS))
        self.note = QLabel()
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        buttons = [('Read currents', 'read'), ('Apply targets', 'apply'),
                   ('Apply in 0.5 A steps', 'step'), ('Restore starting currents', 'restore')]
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
        trial = self.optics.currentData() in TRIAL_LABELS
        self.proposal=trial_model(self.optics.currentData()) if trial else None
        self.choice.blockSignals(True)
        self.choice.clear()
        for label,key in ([('Try 50%, then 100% if XSR improves','auto'),('Try 50% only','half'),('Try 100% only','full')] if trial else self.legacy_choices):
            self.choice.addItem(label,key)
        if self.proposal and 'half_delta_A' in self.proposal:
            self.choice.setCurrentIndex(self.choice.findData('half'))
        self.measurements.clear()
        self.choice.blockSignals(False)
        self.current=self.readings=self.trial_anchor=self.trial_plan=None
        self.actions['step'].setVisible(not trial)
        self.actions['apply'].setText('Test and keep if XSR improves' if trial else 'Apply targets')
        self.diagnostics.setVisible(trial)
        if trial:self.reset_diagnostics(self.diagnostic_steerers())
        self.description.setText(
            '50% means half of each proposed current change. A test setting is kept if it reduces the measured vertical beam size.'
            if trial else 'Targets are absolute currents from the Nov 26 model. Each 0.5 A step scales the remaining changes proportionally. The 20 µm at the three extraction BPMs is a reference-lattice prediction.')
        if self.proposal and 'half_delta_A' in self.proposal:
            self.description.setText('XSR decides whether the test setting is kept. MB79R ΔY is measured from the first pre-test average in each trial.')
        self.show_values()

    def trial_delta(self):
        return stage_delta(self.trial_plan or self.proposal, self.trial_fraction())

    def trial_fraction(self):
        if self.choice.currentData()=='auto':
            if self.current is None or self.trial_anchor is None:return .5
            if np.allclose(self.current,self.trial_anchor,rtol=0,atol=.001):return .5
            return 1.
        return .5 if self.choice.currentData()=='half' else 1.

    def goal(self):
        if self.optics.currentData() in TRIAL_LABELS:
            base=self.trial_anchor if self.trial_anchor is not None else vector(self.proposal['baseline_A'])
            values = base+self.trial_delta()
            if self.current is not None and self.trial_plan:
                held = np.isin(COILS,self.trial_plan.get('excluded_coils', []))
                values[held] = self.current[held]
            return values
        return target(self.optics.currentData(), self.choice.currentData())

    def show_values(self):
        goal = self.goal()
        trial=self.optics.currentData() in TRIAL_LABELS
        step = ((goal-self.trial_anchor if self.trial_anchor is not None else self.trial_delta()) if trial else
                next_step(self.current, goal) if self.current is not None else None)
        self.grid.horizontalHeaderItem(4).setText('Change from start [A]' if trial else 'Next step [A]')
        self.grid.horizontalHeaderItem(1).setText('Trial baseline [A]' if trial else 'Starting set [A]')
        for i, name in enumerate(COILS):
            self.grid.setItem(i, 0, QTableWidgetItem(name))
            for j, values in enumerate((self.trial_anchor if trial else self.origin, self.current, self.readings, step, goal), 1):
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
        if trial:self.actions['apply'].setEnabled(available and self.trial_anchor is not None)
        self.diagnose_button.setEnabled(available)
        self.repeat_button.setVisible(self.optics.currentData() in DEC11_HALF_DIAGNOSTICS)
        self.repeat_button.setEnabled(available)
        self.actions['restore'].setEnabled(available and self.path.exists())
        if not available:
            message = 'This interface does not support supply currents in amperes.'
        elif trial and self.trial_anchor is None:
            message='Showing the model baseline and offsets. Select Read currents to calculate current targets.'
        elif self.current is None:
            message = 'Select Read currents to preview changes. Starting currents are saved before the first change.'
        else:
            distance = np.max(abs(goal-self.current))
            message = f'Maximum distance to target: {distance:.4f} A.'
        if trial:
            proposal=self.proposal
            fraction=self.trial_fraction()
            if self.trial_plan:
                cal=self.trial_plan['calibration_per_m_per_A']
                scale=self.trial_plan['field_scale']
                message+=f" Live calibration: SD {cal['SD']:+.6g} / SF {cal['SF']:+.6g} m⁻¹/A. Full amplitude uses this fraction of the model field change: {scale:.1%}."
                fraction*=scale
            held=(self.trial_plan or {}).get('excluded_coils', [])
            if held:message+=' Excluded from trial: '+', '.join(held)+'.'
            if not held and ('model_replays' in proposal or 'matching_section_replay' in proposal):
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
            elif not held:
                predicted=predicted_xsr(proposal,fraction)
                replay=proposal['replay']
                message+=f" Model XSR at reference optics: {replay[0]['xsr_um']:.2f} → {predicted:.2f} µm."
                if 'emittance_pm_rad' in replay[0]:
                    emit=np.interp(fraction,[p['fraction'] for p in replay],[p['emittance_pm_rad'] for p in replay])
                    message+=f" Vertical emittance: {replay[0]['emittance_pm_rad']:.2f} → {emit:.2f} pm rad."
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
        trial=self.optics.currentData() in TRIAL_LABELS
        proposal=self.optics.currentData()
        model=self.proposal
        goal = self.goal()
        if trial and mode=='apply':
            mode='sequence' if self.choice.currentData()=='auto' else 'trial'
            goal=vector(self.trial_plan['delta_A']) if mode=='sequence' else self.trial_delta()
        if trial and mode=='read':mode='read_trial'
        groups=6 if mode=='sequence' and self.trial_fraction()==.5 else 3
        preview=self.trial_anchor
        plan=self.trial_plan
        stamp=datetime.now()
        destination=DRTUNING_DIRECTORY/f'{stamp:%Y}'/f'skew_xsr_trial_{stamp:%Y%m%d_%H%M%S_%f}.json'
        self.current = self.readings = self.origin = None
        self.show_values()
        monitor_orbit = bool(model and 'half_delta_A' in model and mode in ('trial', 'sequence'))
        if monitor_orbit:
            self.measurements.setText('Waiting for trial measurements…')
        exclusions=[]
        def work(progress):
            def excluded(event):
                exclusions.append(event)
                self.log_exclusions(event)
            records=[]
            levels=[]
            result=error=None
            try:
                stage_lines = []
                def sample(stage):
                    monitor = TrialOrbitMonitor(self.owner.backend) if monitor_orbit else None
                    baseline = records[0]['mb79r']['mean_y_um'] if monitor and records else None

                    def show_reading(r, bpm):
                        y, dy = bpm['mean_y_um'], bpm['delta_y_um']
                        measured = 'unavailable' if y is None else f'{y:+.1f} µm'
                        change = '—' if dy is None else f'{dy:+.1f} µm'
                        return (f"{stage}: XSR {r['mean']:.2f} µm ({r['count']}/10), "
                                f"MB79R Y {measured} ({bpm['count']}/10), ΔY {change}")

                    def update(r):
                        progress(int(100*(10*len(records)+r['count'])/(10*groups)),f"{stage} XSR {r['count']}/10")
                        if monitor:
                            monitor.read(r['timestamps'][-1])
                            bpm = monitor.result(r, baseline)
                            self.trial_update.emit('\n'.join(stage_lines + [show_reading(r,bpm)]))

                    data = self.owner.backend.sample_xsr(self.owner.service.cancel,count=10,callback=update)
                    entry = dict(stage=stage,xsr=data,tbt_pv_snapshot=tune_snapshot(self.owner.backend,data))
                    if monitor:
                        bpm = monitor.result(data, baseline)
                        if not records and bpm['mean_y_um'] is not None:
                            bpm['delta_y_um'] = 0.
                        entry['mb79r'] = bpm
                        stage_lines.append(show_reading(data,bpm))
                        self.trial_update.emit('\n'.join(stage_lines))
                    records.append(entry)
                    return data
                def level_done(fraction,accepted,settings,readings,message):
                    levels.append(dict(fraction=fraction,accepted=accepted,settings_A=settings,
                                       readbacks_A=readings,message=message))
                result = operate(self.owner.backend, self.path, mode, goal,self.owner.service.cancel.is_set,
                                 proposal=proposal,sample=sample,preview_anchor=preview,level_done=level_done,preview_plan=plan,on_exclude=excluded,on_warning=self.log_warning)
            except Exception as exc:
                error=str(exc)
            if records:
                try:
                    destination.parent.mkdir(parents=True,exist_ok=True)
                    save_checkpoint(destination,dict(schema='dr-skew-xsr-trial-result-1',
                        source_model=model['lattice_sha256'],proposal=proposal,objective=model['objective'],machine=self.owner.backend.identity,
                        coils=COILS,anchor_A=preview,requested_delta_A=goal,calibrated_plan=plan,exclusion_events=exclusions,samples=records,levels=levels,mode=mode,
                        final_settings_A=result[0] if result else None,final_readbacks_A=result[1] if result else None,
                        outcome=result[4] if result else error))
                except OSError as exc:
                    error=((error+'\n') if error else '')+f'Failed to save XSR measurements: {exc}'
            return result,error
        def done(result):
            values, error = result
            if values is not None:
                self.current, self.readings, self.origin = values[:3]
                self.trial_anchor=values[3] if len(values)>3 else None
            elif trial:self.trial_anchor=None
            if mode=='read_trial' and values is not None:self.trial_plan=values[4]
            if trial and self.trial_anchor is None:self.trial_plan=None
            if self.trial_plan and exclusions:
                self.trial_plan=dict(self.trial_plan,excluded_coils=[r['coil'] for r in exclusions[-1]['excluded']])
            self.show_values()
            if mode!='read_trial' and values is not None and len(values)>4:
                self.note.setText(values[4]);self.owner.log(values[4])
            if error:
                self.owner.error(error)
        action={'sequence':'apply','trial':'apply','read_trial':'read'}.get(mode,mode)
        self.owner.start(work, done, label=self.actions[action].text(), show_plot=False)
