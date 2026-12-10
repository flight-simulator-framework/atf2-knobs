"""Beamtime operator workflow for paired skew/XSR observations."""
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PyQt6.QtCore import QLockFile
from PyQt6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QTabWidget, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget)

from .beamtime_agent import BeamtimeEnsemble, COILS, read_snapshot
from .presentation import button, scroll, table_style


def number(lo, hi, value, digits=3):
    w = QDoubleSpinBox()
    w.setDecimals(digits)
    w.setRange(lo,hi)
    w.setSingleStep(10**(-min(digits,2)))
    w.setValue(value)
    return w


def line(*widgets):
    layout = QHBoxLayout()
    for w in widgets:
        layout.addWidget(w)
    return layout


def table(headers):
    t = QTableWidget(0,len(headers))
    t.setHorizontalHeaderLabels(headers)
    table_style(t)
    return t


def sync_file(path, previous, content):
    """Serialize editors and detect changes made since this session was opened."""
    lock = QLockFile(str(path)+'.lock')
    if not lock.tryLock(0):
        raise ValueError('Another window is saving this record.')
    try:
        if (path.read_bytes() if path.exists() else None) != previous:
            raise ValueError('Another window changed this record. Reopen it.')
        with NamedTemporaryFile(dir=path.parent,delete=False) as stream:
            tmp = Path(stream.name)
            try:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        try:
            os.replace(tmp,path)
        finally:
            tmp.unlink(missing_ok=True)
    finally:
        lock.unlock()


class BeamtimePanel(QWidget):
    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.ensemble = BeamtimeEnsemble()
        self.path = None
        self.previous = None
        self.record = self.ensemble.session(owner.backend.identity)
        self.active = None
        self.samples = [None,None]
        self.loading = True
        self.live = owner.backend.identity.startswith('epics:')
        body = QWidget()
        v = QVBoxLayout(body)
        v.addLayout(line(button('New session',self.new),button('Open record',self.open),
                         button('Copy session summary',self.copy_summary)))
        self.file_label = QLabel()
        self.file_label.setWordWrap(True)
        v.addWidget(self.file_label)
        help_text = QLabel('Measure points A and B with the same optics and charge. Set the currents on the operator console and record the XSR size at each point.')
        help_text.setWordWrap(True)
        v.addWidget(help_text)
        self.baseline = button('Read starting currents, calibration and limits',self.snapshot)
        v.addWidget(self.baseline)
        self.origin_label = QLabel()
        self.origin_label.setWordWrap(True)
        v.addWidget(self.origin_label)
        form = QFormLayout()
        v.addLayout(form)
        self.gain = number(-1,1,-.0025,6)
        self.gain.setSingleStep(.0001)
        form.addRow('SF calibration [m⁻¹/A] (op-base default)',self.gain)
        self.center = [number(-100,100,0) for _ in COILS]
        for name,w in zip(COILS,self.center):
            form.addRow(name+' center [A from start]',w)
        self.step = number(.001,5,.10)
        form.addRow('Probe amplitude [±A]',self.step)
        self.sigma = number(.001,20,.06)
        form.addRow('XSR contrast uncertainty including drift [µm]',self.sigma)
        self.policy = QComboBox()
        self.policy.addItems(['Distinguish models','Minimize XSR',*COILS])
        form.addRow('Next measurement',self.policy)
        self.proposal = QLabel()
        self.proposal.setWordWrap(True)
        v.addWidget(self.proposal)
        self.target = []
        self.width = []
        self.read_buttons = []
        for j in range(2):
            label = QLabel()
            w = number(0,1000,0,4)
            w.setSpecialValueText('Unset')
            action = button('Read 10 XSR updates',lambda j=j:self.capture(j))
            self.target.append(label)
            self.width.append(w)
            self.read_buttons.append(action)
            v.addLayout(line(label,w,action))
            w.valueChanged.connect(lambda _,j=j:self.samples.__setitem__(j,None))
        self.note = QLineEdit()
        self.note.setPlaceholderText('Shot ID, charge, XSR after return, optics')
        v.addWidget(self.note)
        self.charge = QCheckBox('Record end-of-linac, BT and DR charges and IOC timestamps with XSR')
        self.charge.setEnabled(self.live)
        v.addWidget(self.charge)
        self.holdout = QCheckBox('Holdout pair (select before measuring to evaluate prediction error)')
        v.addWidget(self.holdout)
        v.addLayout(line(button('Update and save this measurement pair',self.add,True),
                         button('Undo last pair',self.undo)))
        self.feedback = QLabel()
        self.feedback.setWordWrap(True)
        v.addWidget(self.feedback)
        self.stats = QLabel()
        self.stats.setWordWrap(True)
        v.addWidget(self.stats)
        self.tables = QTabWidget()
        self.ranking = table(['Candidate ID','Original rank group','Current weight [%]'])
        self.history = table(['Measurement','Use','Coil','Measured ΔXSR [µm]','Prior prediction [µm]','Residual [µm]'])
        self.tables.addTab(self.ranking,'Candidate models')
        self.tables.addTab(self.history,'Predictions and measurements')
        self.tables.setMinimumHeight(245)
        v.addWidget(self.tables)
        outer = QVBoxLayout(self)
        outer.addWidget(scroll(body))
        for w in [self.gain,*self.center,self.step,self.sigma]:
            w.valueChanged.connect(self.changed)
        self.policy.currentIndexChanged.connect(self.changed)
        self.loading=False
        self.refresh()

    def message(self,text):
        self.feedback.setText(str(text))

    def clear_pair(self):
        self.samples = [None,None]
        for w in self.width:
            w.setValue(0)
        self.note.clear()

    def changed(self,*_):
        if self.loading:
            return
        self.clear_pair()
        self.record['gain'] = self.gain.value()
        self.refresh()

    def refresh(self):
        self.active = None
        weights = None
        self.file_label.setText(str(self.path) if self.path else 'Choose a save location when recording the first measurement pair.')
        fixed = bool(self.record['observations'])
        origin = self.record['origin_A']
        self.baseline.setEnabled(self.live and not fixed and self.record['backend']==self.owner.backend.identity)
        self.gain.setEnabled(not fixed and origin is None)
        origin_text = ('Starting currents are the manual reference. Proposals are current offsets.' if origin is None else
                       f'Starting current SF1R.1 {origin[0]:.3f} A / SF1R.32 {origin[1]:.3f} A.')
        self.origin_label.setText(f'{origin_text} Response predicted from {self.ensemble.reference} optics.')
        try:
            weights,checks = self.ensemble.posterior(self.record)
            rows = self.ensemble.probes(self.record,weights,[w.value() for w in self.center],
                                        self.step.value(),self.sigma.value())
            policy = self.policy.currentIndex()
            if policy == 0:
                self.active = max(rows,key=lambda r:r['separation'])
            elif policy == 1:
                self.active = min(rows,key=lambda r:r['expected_xsr_change_um'])
            else:
                self.active = next(r for r in rows if r['coil']==COILS[policy-2])
        except (ValueError,StopIteration) as exc:
            self.proposal.setText(str(exc) or 'No comparable measurement points at these settings.')
        for j,b in enumerate(self.read_buttons):
            b.setEnabled(bool(self.active) and self.live and origin is not None
                         and self.record['backend']==self.owner.backend.identity)
            if not self.active:
                self.target[j].setText('—')
        if self.active:
            r = self.active
            self.proposal.setText(f"Proposed coil {r['coil']}. Predicted ΔXSR (B−A) {r['mean_um']:+.3f} µm, standard deviation across models {r['spread_um']:.3f} µm."
                                  f" Median for top 10 / remaining 57 {r['top_median_um']:+.3f} / {r['others_median_um']:+.3f} µm."
                                  f" Weight predicting a smaller size than the current center {100*r['probability_narrower']:.0f}%"
                                  f"({'AB'[r['best']]}, mean change {r['expected_xsr_change_um']:+.3f} µm).")
            for j,pt in enumerate(r['points']):
                axis = COILS.index(r['coil'])
                loc = f'ΔI {pt[axis]:+.3f} A'
                if origin is not None:
                    loc += f'({origin[axis]+pt[axis]:.3f} A)'
                self.target[j].setText(f"{'AB'[j]} point {r['coil']} {loc} XSR [µm]")
        if weights is None:
            return
        held = [c for o,c in zip(self.record['observations'],checks) if o.get('holdout')]
        validation = ''
        if held:
            mae = np.mean([abs(c['residual_um']) for c in held])
            equal = np.mean([abs(c['measured_um']-c['equal_weight_prediction_um']) for c in held])
            validation = f' Holdout: {len(held)} pairs, mean absolute error {mae:.3f} µm (67 equally weighted: {equal:.3f} µm)'
        self.stats.setText(f"Measured {len(checks)} pairs, effective candidates {1/(weights@weights):.1f} / 67, weight in original top 10 {100*weights[self.ensemble.top].sum():.1f}%"
                           + validation
                           + (' The latest measurement differs from every prediction by at least three uncertainties. Check optics, charge and drift.'
                              if checks and checks[-1]['outside'] else ''))
        order = np.argsort(-weights,kind='stable')
        self.ranking.setRowCount(len(order))
        for row,k in enumerate(order):
            self.set_row(self.ranking,row,[self.ensemble.ids[k],'Top 10' if self.ensemble.top[k] else 'Remaining 57',f'{100*weights[k]:.3f}'])
        self.history.setRowCount(len(checks))
        for i,(obs,c) in enumerate(zip(self.record['observations'],checks)):
            self.set_row(self.history,i,[i+1,'Holdout' if obs.get('holdout') else 'Update',obs['coil'],f"{c['measured_um']:+.4f}",f"{c['prior_prediction_um']:+.4f}",f"{c['residual_um']:+.4f}"])

    @staticmethod
    def set_row(table,row,values):
        for j,value in enumerate(values):
            table.setItem(row,j,QTableWidgetItem(str(value)))

    def new(self):
        self.set_session(self.ensemble.session(self.owner.backend.identity),None,None)

    def set_session(self,record,path,raw):
        self.ensemble.posterior(record)
        controls = record.get('controls',{})
        center = controls.get('center_A',[0.,0.])
        self.loading=True
        try:
            self.gain.setValue(record['gain'])
            for w,x in zip(self.center,center,strict=True):
                w.setValue(x)
            self.step.setValue(controls.get('step_A',.1))
            self.sigma.setValue(controls.get('uncertainty_um',.06))
            self.policy.setCurrentIndex(controls.get('policy',0))
            self.record,self.path,self.previous = record,path,raw
            self.clear_pair()
            self.holdout.setChecked(False)
            self.message('')
        finally:
            self.loading=False
        self.refresh()

    def open(self):
        name,_=QFileDialog.getOpenFileName(self,'Open beamtime record',self.owner.correction_data_directory(),'JSON (*.json)')
        if name:
            try:
                path=Path(name)
                raw=path.read_bytes()
                self.set_session(json.loads(raw),path,raw)
            except (OSError,TypeError,KeyError,IndexError,ValueError) as exc:
                self.message(exc)

    def snapshot(self):
        def done(snap):
            self.record.update(snap)
            self.gain.setValue(snap['gain'])
            for w in self.center:
                w.setValue(0)
            self.clear_pair()
            self.refresh()
        self.owner.start(lambda _:read_snapshot(self.owner.backend),done,label='Read skew reference',show_plot=False,monitor_rf=False)

    def capture(self,j):
        expected=np.asarray(self.active['points'][j])
        origin=np.asarray(self.record['origin_A'])
        backend=self.owner.backend
        capture_charge=self.charge.isChecked()
        def read_position():
            snap=read_snapshot(backend)
            offset=np.asarray(snap['origin_A'])-origin
            if not np.isclose(snap['gain'],self.record['gain']) or np.max(abs(offset-expected))>.025:
                raise ValueError('Current readback or calibration differs from the measurement point.')
            return offset
        def work(_):
            start=read_position()
            value=backend.sample_xsr(self.owner.service.cancel,count=10)
            end=read_position()
            self.ensemble.predict(self.record,[(start+end)/2])
            charges={}
            if capture_charge:
                for device in ('LNE','BTE','DR'):
                    pv=f'BIM:{device}:nparticles'
                    self.owner.service.check_cancel()
                    try:
                        reading=backend.metadata(pv)
                        charge,stamp=float(reading['value']),float(reading['timestamp'])
                        if not np.isfinite([charge,stamp]).all():
                            raise ValueError('nonfinite charge data')
                        charges[pv]=dict(value=charge,ioc_timestamp=stamp)
                    except (ValueError,RuntimeError,TimeoutError,OSError,TypeError) as exc:
                        charges[pv]=dict(error=str(exc))
            return dict(offset_A=((start+end)/2).tolist(), xsr_um=float(value['mean']),
                        readings_um=np.asarray(value['values']).tolist(), timestamps=list(value['timestamps']),
                        source='XSR:PROJ_V_SIGMA',readback_before_A=(start+origin).tolist(),readback_after_A=(end+origin).tolist(),
                        charge_snapshot=charges,charge_same_shot_verified=False)
        def done(data):
            self.width[j].setValue(data['xsr_um'])
            self.samples[j]=data
            self.message(f"{'AB'[j]}: acquired 10 fresh XSR updates.")
        self.owner.start(work,done,label='Read skew currents and XSR',show_plot=False,monitor_rf=False)

    def commit(self, record):
        weights,checks=self.ensemble.posterior(record)
        record['controls']=dict(center_A=[w.value() for w in self.center],step_A=self.step.value(),
                                uncertainty_um=self.sigma.value(),policy=self.policy.currentIndex())
        record['weights_by_id']={str(k):float(w) for k,w in zip(self.ensemble.ids,weights)}
        record['prediction_checks']=checks
        path=self.path
        if path is None:
            default=Path(self.owner.correction_data_directory())/f"beamtime_skew_{datetime.now():%Y%m%d_%H%M%S}.json"
            name,_=QFileDialog.getSaveFileName(self,'Save beamtime record',str(default),'JSON (*.json)')
            if not name:
                return
            path=Path(name)
        data=json.dumps(record,ensure_ascii=False,allow_nan=False,indent=2).encode()
        sync_file(path,self.previous,data)
        self.record,self.path,self.previous=record,path,data
        self.clear_pair()
        self.refresh()
        self.message('Saved measurements and candidate weights.')

    def add(self):
        if not self.active:
            return
        try:
            points=[s or dict(offset_A=self.active['points'][j],xsr_um=self.width[j].value(),source='manual')
                    for j,s in enumerate(self.samples)]
            record=copy.deepcopy(self.record)
            record['observations'].append(dict(coil=self.active['coil'],time=datetime.now(timezone.utc).isoformat(),
                points=points,contrast_uncertainty_um=self.sigma.value(),note=self.note.text(),holdout=self.holdout.isChecked()))
            self.commit(record)
        except (OSError,ValueError) as exc:
            self.message(exc)

    def undo(self):
        if self.record['observations']:
            record=copy.deepcopy(self.record)
            record['observations'].pop()
            try:
                self.commit(record)
            except (OSError,ValueError) as exc:
                self.message(exc)

    def copy_summary(self):
        text=[self.file_label.text(),self.origin_label.text(),self.stats.text(),self.proposal.text(),
              *(label.text() for label in self.target)]
        text.append('Highest current weights: '+', '.join(
            f"{self.ranking.item(j,0).text()} ({self.ranking.item(j,2).text()}%)"
            for j in range(min(5,self.ranking.rowCount()))))
        for obs,c in zip(self.record['observations'],self.record.get('prediction_checks',[])):
            a,b=obs['points']
            text.append(f"{obs['time']} {obs['coil']} {'Holdout' if obs.get('holdout') else 'Update'} "
                        f"ΔI at A {a['offset_A']} / B {b['offset_A']} A, measured ΔXSR {c['measured_um']:+.3f} µm "
                        f" (contrast uncertainty {obs['contrast_uncertainty_um']:.3f} µm), prior prediction {c['prior_prediction_um']:+.3f} µm {obs['note']}")
        QApplication.clipboard().setText('\n'.join(text))
        self.message('Session summary copied.')
