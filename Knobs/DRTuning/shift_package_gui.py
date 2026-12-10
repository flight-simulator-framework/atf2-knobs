"""DRTuning beamtime acquisition, persistent local fit and next-probe display."""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from PyQt6.QtWidgets import (QCheckBox,QComboBox,QFileDialog,QFormLayout,QLabel,QLineEdit,
                             QTableWidgetItem,QVBoxLayout,QWidget)

from Knobs.DRCorrection.core import Cancelled
from .beamtime_agent_gui import line,number,sync_file,table
from .presentation import button,scroll
from .shift_package import (REFERENCE,append_point,capture_point,capture_state,check_state,
                            diagnostic,diagnostic_change,direction,evaluate,identify_level,local_optics_model,open_package)


class ShiftPackagePanel(QWidget):
    def __init__(self,owner):
        super().__init__()
        self.owner=owner
        self.run=self.path=self.raw=None
        body=QWidget()
        layout=QVBoxLayout(body)
        def label(text):
            w=QLabel(text)
            w.setWordWrap(True)
            layout.addWidget(w)
            return w
        label('68-skew measurement package | SD1R.4 horizontal bump +0.05 mm')
        label('Save the current baseline. Hold the bump, XSR optical path and charge fixed. Measure initial dispersion and representative H/V response once per optics setting.')
        self.conditions=QLineEdit()
        self.conditions.setPlaceholderText('Optics, bump closure, XSR path and magnification, charge, storage time and lattice check')
        self.floor=number(.001,20,.06)
        form=QFormLayout()
        form.addRow('Operating conditions',self.conditions)
        form.addRow('Round-trip uncertainty floor from repeats [µm]',self.floor)
        layout.addLayout(form)
        layout.addLayout(line(button('New record',self.new),button('Resume record',self.reopen)))
        self.location=label('')
        self.status=label('')
        self.currents=table(['Skew','Half ΔI [A]','Full ΔI [A]','Next ΔI [A]'])
        self.currents.setMaximumHeight(160)
        direction=json.loads(REFERENCE.read_text())['delta_A']
        self.currents.setRowCount(len(direction))
        for i,(coil,d) in enumerate(direction.items()):
            for j,value in enumerate((coil,f'{.5*d:+.4f}',f'{d:+.4f}')):
                self.currents.setItem(i,j,QTableWidgetItem(value))
        layout.addWidget(self.currents)
        label('Set skew currents on the operator console relative to the starting baseline. Keep the bump fixed during XSR acquisition. Update the local response with independent baseline–candidate–baseline triplets.')
        self.bump=QCheckBox('Confirmed closed +0.05 mm SD1R.4 bump, optical path and charge at this point')
        self.ok=QCheckBox('Injection capture, storage, extraction and EXT orbit within operating limits')
        self.note=QLineEdit()
        self.note.setPlaceholderText('Shot ID/time, charge ratio, EXT jitter and assessment')
        for widget in (self.bump,self.ok,self.note):layout.addWidget(widget)
        self.point=button('Acquire 10 XSR updates and tunes at this point',self.acquire,True)
        layout.addWidget(self.point)
        self.fit=label('')
        label('After reproducing the full-amplitude effect, test the alternative distribution toward the historical 10.76 pm solution in steps of up to 0.10 A per coil. The next point is relative to session start.')
        label('Additional diagnostics. Verify target and amplitude before starting. RF moves by half the span in each direction. The selected steerer is probed and restored. Both planes, errors and BPM masks are saved.')
        self.rf=number(.01,10,1.,2)
        self.amp=number(.01,1,.05,2)
        self.planes={}
        self.diag_buttons=[]
        for axis,names in [('x',owner.backend.hcorrectors),('y',owner.backend.vcorrectors)]:
            combo=QComboBox()
            combo.addItems(list(names))
            self.planes[axis]=combo
        form=QFormLayout()
        form.addRow('Full RF span [kHz]',self.rf)
        form.addRow('Steerer half amplitude [A]',self.amp)
        layout.addLayout(form)
        for key,title in [('dispersion','Measure dispersion with RF'),('x','Measure X/Y response to horizontal steerer'),('y','Measure X/Y response to vertical steerer')]:
            action=button(title,lambda key=key:self.probe(key))
            self.diag_buttons.append(action)
            if key in self.planes:
                layout.addLayout(line(self.planes[key],action))
            else:
                layout.addWidget(action)
        self.diag_info=label('')
        layout.addStretch()
        outer=QVBoxLayout(self)
        outer.addWidget(scroll(body))
        self.refresh()

    def refresh(self):
        run=self.run
        self.location.setText(f"{self.path} | Conditions: {run['conditions']} | Contrast uncertainty floor {run['contrast_floor_um']:g} µm" if run else 'Select a record file.')
        active=bool(run) and run['backend']==self.owner.backend.identity
        infer=evaluate(run) if run else {}
        scale=infer.get('next_scale')
        self.point.setEnabled(active and scale is not None and self.owner.backend.identity.startswith('epics:'))
        for b in self.diag_buttons:b.setEnabled(active)
        label={0:'Starting baseline (ΔI = 0)',.5:'Half amplitude',1:'Full amplitude',1.5:'Extension 1',2:'Extension 2',2.5:'Extension 3',None:'Hold / verify'}
        offsets=direction(run['reference'],scale) if run and scale is not None else {}
        for i in range(self.currents.rowCount()):
            name=self.currents.item(i,0).text()
            self.currents.setItem(i,3,QTableWidgetItem(f'{offsets[name]:+.4f}' if name in offsets else '—'))
        self.status.setText(f"Next point: {label[scale]} {infer['decision']}" if run else '')
        if not run:
            self.fit.clear()
            self.diag_info.clear()
            return
        expected=infer['predicted_next_contrast_um']
        contrast=f'{expected:+.3f} µm' if expected is not None else '—'
        self.fit.setText(f"Completed {len(infer['cycles'])} round trips. Fixed-bump XSR contrast scale {infer['gain']:.2f} ± {infer['gain_sd']:.2f} (posterior SD)."
                         f" Confirmed point: {label[infer['best_scale']]}. Next candidate minus center ΔXSR {contrast}. Vertical emittance is a lattice estimate.")
        if scale is not None:
            prediction=next(p for p in run['reference']['predictions'] if p['scale']==scale)
            h=prediction['Qx']%1
            v=prediction['Qy']%1
            self.fit.setText(self.fit.text()+f" Nov 26 fixed-bump lattice at this point: εy {prediction['emit_pm']:.2f} pm, "
                             f"source σy {prediction['source_um']:.3f} µm, folded H {min(h,1-h):.5f} / V {min(v,1-v):.5f}.")
        if run['points']:
            point=run['points'][-1]
            h,v=point['tunes']['tunes']
            self.fit.setText(self.fit.text()+f" Latest measurement: XSR {point['xsr']['mean']:.3f} µm, "
                             f"folded H {min(h%1,1-h%1):.5f} / V {min(v%1,1-v%1):.5f}.")
        if infer['cycles']:
            last=infer['cycles'][-1]
            self.fit.setText(self.fit.text()+f" Latest round trip: prior {last['before_fit_um']:+.3f}, measured {last['contrast_um']:+.3f} ± {last['sigma_um']:.3f} µm.")
        notes=[]
        for d in run['diagnostics'][-3:]:
            checks=d.get('comparison') or {}
            summary=', '.join(f"{axis}: RMS difference {v['rms']:.3g} / sampling error {v['sample_noise']:.3g} {d['unit']}" for axis,v in checks.items())
            model=d.get('local_response') or {}
            if any('withheld_setting' in fit for fit in model.values()):
                summary+=' Recorded prediction residual at a held-out setting.'
            elif model:
                summary+=' Updated sensitivity between measured settings.'
            notes.append(f"{d['kind']} {d.get('actuator') or ''} {summary or 'Save reference measurement'}")
        self.diag_info.setText('Diagnostic records: '+str(len(run['diagnostics']))+' entries. '+' ／ '.join(notes))

    def save(self,run):
        run=dict(run,model=evaluate(run))
        raw=json.dumps(run,ensure_ascii=False,allow_nan=False).encode()
        sync_file(self.path,self.raw,raw)
        self.raw,self.run=raw,run
        self.refresh()

    def new(self):
        try:
            run=open_package(self.owner.backend.identity,self.conditions.text(),self.floor.value())
            default=Path(self.owner.correction_data_directory())/f"shift68_{datetime.now():%Y%m%d_%H%M%S}.json"
            path,_=QFileDialog.getSaveFileName(self,'New record',str(default),'JSON (*.json)')
            if not path:return
            raw=json.dumps(dict(run,model=evaluate(run)),ensure_ascii=False,allow_nan=False).encode()
            path=Path(path)
            sync_file(path,None,raw)
            self.run,self.path,self.raw=run,path,raw
            self.reset_confirmation()
            self.refresh()
        except (ValueError,OSError) as e:self.owner.error(str(e))

    def reopen(self):
        name,_=QFileDialog.getOpenFileName(self,'Open record',self.owner.correction_data_directory(),'JSON (*.json)')
        if not name:return
        try:
            path=Path(name)
            raw=path.read_bytes()
            run=json.loads(raw)
            if (run['schema']!='dr-shift68-1' or run['reference_sha256']!=hashlib.sha256(REFERENCE.read_bytes()).hexdigest()
                    or run['reference']!=json.loads(REFERENCE.read_text())):
                raise ValueError('Reference model version differs.')
            evaluate(run)
            self.path,self.raw,self.run=path,raw,run
            self.conditions.setText(run['conditions'])
            self.floor.setValue(run['contrast_floor_um'])
            self.reset_confirmation()
            self.refresh()
        except (KeyError,TypeError,ValueError,OSError) as e:self.owner.error(str(e))

    def reset_confirmation(self):
        self.bump.setChecked(False)
        self.ok.setChecked(False)
        self.note.clear()

    def start_measurement(self, work, done, label):
        backend = self.owner.backend
        live = backend.identity.startswith('epics:')
        def measure(progress):
            baseline = None
            while True:
                try:
                    state = capture_state(backend) if live else backend.snapshot()
                    if baseline is None:
                        baseline = state
                    elif live:
                        check_state(backend, baseline, state)
                    elif not backend.same_settings(baseline, state):
                        raise ValueError('Machine settings differ from the start of this measurement.')
                    return work(progress)
                except Cancelled:
                    raise
                except (ValueError, RuntimeError, OSError) as exc:
                    self.owner.wait_for_measurement_decision(f'{label}: {exc}  |  Saved: {self.path}')
        self.owner.start(measure, done, label=label, show_plot=False)

    def acquire(self):
        if not self.bump.isChecked() or not self.note.text().strip():
            self.owner.error('Confirm the fixed bump and record the shot and operating checks.')
            return
        run=self.run
        scale=evaluate(run)['next_scale']
        ok,note=self.ok.isChecked(),self.note.text()
        def done(point):
            updated=append_point(run,point)
            if run['origin'] is None:
                diagnostics=[]
                for old in run['diagnostics']:
                    item=dict(old)
                    try:
                        check_state(self.owner.backend,point['before'],old['state'])
                        item['scale']=0.
                    except ValueError:
                        pass
                    diagnostics.append(item)
                updated['diagnostics']=diagnostics
            self.save(updated)
            self.reset_confirmation()
        self.start_measurement(lambda _:capture_point(self.owner.backend,self.owner.service.cancel,run,scale,ok,note),
                               done, 'Fixed-bump XSR and tunes')

    def probe(self,kind):
        owner=self.owner
        run=self.run
        magnet=self.planes[kind].currentText() if kind in self.planes else None
        amp=self.rf.value() if kind=='dispersion' else self.amp.value()
        panel=owner.panels['orbit']
        if magnet in panel.options.fixed_actuators:
            owner.error('This steerer is disabled on the COD panel. Select another steerer.')
            return
        excluded=tuple(owner.panels['dispersion'].options.excluded_bpms)
        def work(progress):
            live=owner.backend.identity.startswith('epics:')
            state=capture_state if live else lambda b:b.snapshot()
            before=state(owner.backend)
            result=diagnostic(owner.service,kind,magnet,amp,excluded,progress)
            after=state(owner.backend)
            if live:check_state(owner.backend,before,after)
            elif not owner.backend.same_settings(before,after):raise ValueError('Could not verify restoration after diagnostics.')
            result['after_points']=len(run['points'])
            result['state']=before
            result['scale']=identify_level(owner.backend,run,before) if live else None
            result['local_response']=local_optics_model(run['diagnostics'],result)
            for old in reversed(run['diagnostics']):
                if (all(old[k]==result[k] for k in ('kind','actuator','names','amplitude','unit'))
                        and owner.backend.same_settings(old['state'],before)
                        and all(before.get(k)==old['state'].get(k) for k in ('calibration','main_setpoints'))):
                    result['comparison']=diagnostic_change(result,old)
                    result['compared_to']=old['time']
                    result['changed']=any(v['n_above_3sigma']>=3 and v['rms']>3*v['sample_noise']
                                          for v in result['comparison'].values())
                    break
            return result
        self.start_measurement(work,lambda d:self.save({**run,'diagnostics':[*run['diagnostics'],d]}),
                               'RF dispersion round trip' if magnet is None else magnet+' response column round trip')
