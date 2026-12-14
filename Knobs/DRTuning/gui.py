"""DRTuning launcher: one shared interface, serialized machine operations."""
import json
import re
import time
import traceback
from datetime import datetime
from queue import Empty, Queue
from threading import Event
from pathlib import Path
from uuid import uuid4
from PyQt6.QtCore import Qt,QThread,QTimer,QSettings,pyqtSignal
from PyQt6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QLabel,
    QComboBox,QLineEdit,QPushButton,QFileDialog,QSpinBox,QCheckBox,QMessageBox,QDialog,QTreeWidget,QTreeWidgetItem,QSplitter)
from Knobs.data_paths import OP_TEMPFILES_DIRECTORY,year_directory
from Knobs.DRCorrection.gui import DRCorrectionWindow,TBTPanel,Task
from Knobs.DRCorrection.backends import DemoBackend,StoredBackend
from Knobs.DRCorrection.core import Cancelled,Options,serial
from . import epics
from .qmod_gui import QModPanel,HERE,FAMILIES
from .optics import phase_beta
from .hardware import load_hardware_profile
from .model import name as magnet_name
from .vertical_dispersion import VerticalDispersionPanel
from .qm_checkpoint import SaveAndEnd,save_recovery
from .tbt_io import JST,bundle_stem,load_waveform


# Existing live defaults and the two monitors flagged in the December ZV review.
DR_SUSPECT_BPMS = frozenset({'MB1R', 'MB12R', 'MB61R', 'MB95R'})
DR_DECEMBER_BPMS = frozenset({'MB38R', 'MB81R'})


class TuningTBTPanel(TBTPanel):
    def __init__(self,window):
        QWidget.__init__(self);self.window=window;self.wave=None;self.estimate=None
        self.phase_model=None;self.phase_result=None
        from types import SimpleNamespace
        from PyQt6.QtWidgets import QFormLayout,QDoubleSpinBox,QSplitter,QTableWidget,QAbstractItemView
        from Knobs.DRCorrection.gui import Plot
        from .presentation import button,group,scroll
        self.legacy=SimpleNamespace()
        layout=QVBoxLayout(self);split=QSplitter();layout.addWidget(split)
        controls=QWidget();left=QVBoxLayout(controls)
        box,v=group('1. Waveform acquisition');left.addWidget(box)
        self.fresh=QCheckBox('Acquire a new shot')
        self.fresh.setToolTip('Temporarily selects DRBPM:ORBIT_MODE = 0 (TBT), verifies the readback, and restores the original mode after acquisition, failure or cancellation.')
        self.fresh.setChecked(False)
        self.fresh.setEnabled(hasattr(window.backend,'tbt_acquire'));v.addWidget(self.fresh)
        form=QFormLayout();form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows);v.addLayout(form)
        self.turns=QSpinBox();self.turns.setRange(16,1024);self.turns.setValue(1024)
        self.start_acquisition=QSpinBox();self.start_acquisition.setRange(1,10000000)
        self.start_acquisition.setValue(369350 if window.backend.label.startswith('EPICS') else 1)
        self.start_acquisition.setEnabled(False);self.fresh.toggled.connect(self.start_acquisition.setEnabled)
        form.addRow('Turns',self.turns);form.addRow('First turn (new shot)',self.start_acquisition)
        self.update_button=button('Read waveform (Update)',self.acquire,True);v.addWidget(self.update_button)
        self.legacy.pushButtonUpdate=self.update_button
        self.fresh.toggled.connect(lambda checked:self.update_button.setText('Acquire new shot (Update)' if checked else 'Read waveform (Update)'))
        self.read_note=QLabel('Live: reads existing waveforms by default.\nNew shots use the external exciter.');self.read_note.setWordWrap(True);v.addWidget(self.read_note)
        row=QHBoxLayout();row.addWidget(button('Open ALLDATA / JSON',self.load));row.addWidget(button('Save',self.save));v.addLayout(row)
        self.acquisition_status=QLabel('No data yet. Press Update to read waveforms.');self.acquisition_status.setWordWrap(True);v.addWidget(self.acquisition_status)
        self.legacy.lineEditSCANSTATUS=self.acquisition_status
        box,v=group('2. Display and analysis');left.addWidget(box);form=QFormLayout();form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows);v.addLayout(form)
        self.bpm=QComboBox();self.bpm.addItems(window.backend.bpm_names)
        self.axis=QComboBox();self.axis.addItems(['BPM_X','BPM_Y','BPM_INTENSITY'])
        self.start_turn=QSpinBox();self.start_turn.setRange(1,1008);self.start_turn.setValue(3)
        form.addRow('BPM',self.bpm);form.addRow('Signal',self.axis);form.addRow('Fit start turn',self.start_turn)
        self.stats=QLabel('Mean / std: no data');self.stats.setWordWrap(True);v.addWidget(self.stats)
        self.analysis_button=button('Calculate tune / beta',self.analyze,True);v.addWidget(self.analysis_button)
        self.legacy.pushButtonFFTcalc=self.analysis_button
        v.addWidget(button('Calculate phase beta',self.phase_calculate))
        v.addWidget(button('Load phase optics',self.load_phase))
        v.addWidget(button('Use RFTrack model phase optics',self.model_phase))
        v.addWidget(button('SR / SR2 beta fit',self.sr_beta))
        box,v=group('Absolute beta calibration');left.addWidget(box)
        self.qm_reference=None
        self.scale_mode=QComboBox()
        self.scale_mode.addItem('Relative / single BPM','single')
        self.scale_mode.addItem('QM measurements + TBT amplitude','qm')
        self.scale_mode.addItem('TBT phase + amplitude','phase')
        self.scale_mode.addItem('Compare QM and phase + amplitude','compare')
        v.addWidget(self.scale_mode)
        v.addWidget(button('Open QM beta measurements…',self.open_qm_reference))
        self.scale_source=QLabel();self.scale_source.setWordWrap(True);v.addWidget(self.scale_source)
        self.reference=QCheckBox('Use beta reference');v.addWidget(self.reference)
        self.reference_planes=QComboBox();self.reference_planes.addItems(['X and Y','X only','Y only']);v.addWidget(self.reference_planes)
        self.beta_x=QDoubleSpinBox();self.beta_y=QDoubleSpinBox();form=QFormLayout();form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows);v.addLayout(form)
        for title,w in [('βx [m]',self.beta_x),('βy [m]',self.beta_y)]:
            w.setRange(.001,1000.);w.setValue(8.);w.setEnabled(False);form.addRow(title,w);self.reference.toggled.connect(w.setEnabled)
        self.reference_planes.setEnabled(False);self.reference.toggled.connect(self.reference_planes.setEnabled)
        self.reference_hint=QLabel('For a single reference, enter the known beta at the selected BPM. The initial 8 m is a placeholder.')
        self.reference_hint.setWordWrap(True);v.addWidget(self.reference_hint)
        self.exciter=QComboBox();self.exciter.addItems(['External / no pulse']+window.backend.hcorrectors+window.backend.vcorrectors)
        self.pulse_A=QDoubleSpinBox();self.pulse_A.setRange(-5.,5.);self.pulse_A.setDecimals(3);self.pulse_A.setValue(.1)
        if not window.backend.label.startswith('EPICS'):
            box,v=group('Simulation excitation');left.addWidget(box);v.addWidget(self.exciter);v.addWidget(self.pulse_A);self.exciter.setCurrentIndex(1)
        else:self.exciter.hide();self.pulse_A.hide()
        box,v=group('Files / acquisition');left.addWidget(box)
        self.legacy.checkBoxAutoSave=QCheckBox('Auto-save after acquisition');v.addWidget(self.legacy.checkBoxAutoSave)
        self.legacy.lineEditANALYSEFILEPATH=QLineEdit(window.correction_data_directory())
        v.addWidget(self.legacy.lineEditANALYSEFILEPATH)
        v.addWidget(button('Choose output folder',self.select_save_directory));v.addWidget(button('Import legacy text',self.load_text))
        v.addWidget(button('Show acquisition settings',self.status))
        self.legacy.checkBoxSCANUP=QCheckBox('Advance first turn');self.legacy.checkBoxSCANDOWN=QCheckBox('Rewind first turn')
        v.addWidget(self.legacy.checkBoxSCANUP);v.addWidget(self.legacy.checkBoxSCANDOWN)
        self.legacy.lineEditTurn_2=QLineEdit('1024');form=QFormLayout();form.addRow('Turn step',self.legacy.lineEditTurn_2);v.addLayout(form)
        self.legacy.checkBoxSCANUP.toggled.connect(lambda checked:self.legacy.checkBoxSCANDOWN.setChecked(False) if checked else None)
        self.legacy.checkBoxSCANDOWN.toggled.connect(lambda checked:self.legacy.checkBoxSCANUP.setChecked(False) if checked else None)
        self.legacy.checkBoxEXTshot=QCheckBox('Use extraction turn');v.addWidget(self.legacy.checkBoxEXTshot);self.legacy.checkBoxEXTshot.clicked.connect(self.extraction_turn)
        left.addStretch();area=scroll(controls);area.setMinimumWidth(305);split.addWidget(area)
        result=QWidget();right=QVBoxLayout(result)
        self.note=QLabel('Waveform, FFT, beta and phase appear here.');self.note.setWordWrap(True);right.addWidget(self.note)
        self.graph=QComboBox();self.graph.addItems(['Waveform','FFT spectrum','Beta','Phase','Overview (large window)']);right.addWidget(self.graph)
        self.plot=Plot();right.addWidget(self.plot,1)
        self.scale_table=QTableWidget(0,6)
        self.scale_table.setHorizontalHeaderLabels(['Plane','Reference BPM','β ref [m]','Amp [mm]','Scale [m/mm²]','QM / BPM triplet'])
        self.scale_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.scale_table.verticalHeader().hide();self.scale_table.setMaximumHeight(165)
        right.addWidget(self.scale_table);self.scale_table.hide()
        self.comparison_table=QTableWidget(0,9)
        self.comparison_table.setHorizontalHeaderLabels(['BPM']+[
            title for axis in ('x','y') for title in
            (f'QM β{axis} [m]',f'Phase β{axis} [m]',f'Δβ{axis} [m]',f'Δβ{axis} [%]')])
        self.comparison_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.comparison_table.verticalHeader().hide();self.comparison_table.setMaximumHeight(180)
        right.addWidget(self.comparison_table);self.comparison_table.hide()
        self.scale_mode.currentIndexChanged.connect(self.change_scale_mode)
        self.plot.figure.text(.5,.5,'No waveform loaded\nPress Update or open a saved file',ha='center',va='center',fontsize=14,color='#64748b')
        split.addWidget(result);split.setSizes([320,800]);split.setStretchFactor(1,1)
        self.bpm.currentIndexChanged.connect(self.draw);self.axis.currentIndexChanged.connect(self.draw)
        self.bpm.currentIndexChanged.connect(lambda _:self.statistics() if self.wave is not None else None)
        self.graph.currentIndexChanged.connect(self.draw)
        nominal=HERE/'forms/nominal_phase_optics.json'
        if window.backend.label.startswith('RFTrack') and nominal.exists():self.phase_model=json.loads(nominal.read_text())
    def step_turn(self,direction):
        try:
            step=int(self.legacy.lineEditTurn_2.text())
            if step<=0:raise ValueError()
            self.start_acquisition.setValue(self.start_acquisition.value()+direction*step)
        except ValueError:self.window.error('Turn step must be a positive integer')
    def select_save_directory(self,*_):
        path=QFileDialog.getExistingDirectory(self,'TBT output directory',self.window.correction_data_directory())
        if path:self.legacy.lineEditANALYSEFILEPATH.setText(path)
        else:self.legacy.checkBoxAutoSave.setChecked(False)
    def extraction_turn(self,checked):
        if not checked:return
        turn=getattr(self.window.backend,'profile',{}).get('tbt',{}).get('extraction_turn')
        if turn is None:
            self.window.error('Set the confirmed extraction_turn in the hardware profile');self.legacy.checkBoxEXTshot.setChecked(False)
        else:self.start_acquisition.setValue(int(turn))
    def load(self):
        path,_=QFileDialog.getOpenFileName(self,'Turn1024 ALLDATA / TBT session',
            self.window.correction_data_directory(),'ALLDATA or JSON (*.dat *.DAT *.json)')
        if not path:return
        try:
            self.received(load_waveform(path))
        except (OSError,ValueError,TypeError,IndexError,KeyError,AttributeError) as exc:
            self.window.error(str(exc))

    def acquire(self):
        if self.fresh.isChecked():
            if self.legacy.checkBoxSCANUP.isChecked():self.step_turn(1)
            elif self.legacy.checkBoxSCANDOWN.isChecked():self.step_turn(-1)
        b=self.window.backend;turns=self.turns.value();start=self.start_acquisition.value()
        self.acquisition_status.setText('Reading... Previous data is retained until success.')
        if hasattr(b,'tbt_acquire') and self.fresh.isChecked():
            options=dict(allow_waveform_fallback=True) if isinstance(b,epics.LiveBackend) else {}
            action=lambda progress:b.tbt_acquire(turns,start,cancel=self.window.service.cancel,progress=progress,**options)
            label='TBT new shot'
        elif hasattr(b,'read_tbt'):
            action=lambda progress:b.read_tbt(turns,cancel=self.window.service.cancel,progress=progress)
            label='TBT waveform read'
        else:
            if start!=1 and not hasattr(b,'tbt_acquire'):
                self.window.error('RFTrack currently records from turn 1; select an analysis window after acquisition');return
            if b.label.startswith('RFTrack'):
                pulse=None if self.exciter.currentIndex()==0 else dict(corrector=self.exciter.currentText(),delta_A=self.pulse_A.value(),turn=1)
                action=lambda _:b.tbt(turns,pulse,cancel=self.window.service.cancel)
            else:action=lambda _:b.tbt(turns)
            label='TBT acquisition'
        previous=self.wave
        estimate=self.estimate
        path=Path(self.window.correction_data_directory())/f'tbt_recovery_{datetime.now(JST):%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}.json'
        controls=[]
        if label=='TBT new shot' and isinstance(b,epics.LiveBackend):
            config=b.profile.get('tbt',{}).get('acquisition',{})
            controls=[config.get('orbit_mode_pv','DRBPM:ORBIT_MODE')]
            controls.extend(config[key] for key in ('mode_pv','shot_mode_pv','turn_pv') if config.get(key))
        def measure(progress):
            baseline=None
            while True:
                try:
                    if controls:
                        current=[b.get(pv) for pv in controls]
                        if baseline is None:baseline=current
                        elif current!=baseline:raise RuntimeError('Restore TBT controls to their initial settings before Resume.')
                    wave=action(progress)
                    wave['received_at']=datetime.now(JST).isoformat()
                    return wave
                except Cancelled:
                    raise
                except (ValueError,RuntimeError,OSError) as exc:
                    if self.window.service.cancel.is_set():raise
                    record=dict(schema='dr-tbt-1' if previous is not None else 'dr-tbt-acquisition-fault-1',
                                waveform=previous,estimate=estimate,failed_acquisition=label,error=str(exc))
                    dest=save_recovery(path,record)
                    self.window.wait_for_measurement_decision(f'{label}: {exc}  |  Saved: {dest}')
        self.window.start(measure,self.received,label=label)
    def received(self,wave):
        self.graph.blockSignals(True);self.graph.setCurrentIndex(0);self.graph.blockSignals(False)
        super().received(wave);self.phase_result=None
        first=wave['turns'][0];last=wave['turns'][-1]
        self.start_turn.setRange(first,max(first,last-15));self.start_turn.setValue(min(first+2,last-15))
        if wave.get('orbit_regime')=='Turn1024 ALLDATA':
            turns=f'{first}–{last}' if wave['absolute_turns_known'] else 'relative turns only'
            quality=f"ALLDATA · {turns} · {wave['source']}"
        elif wave.get('tune_event_unavailable'):
            quality='Tune PV unavailable. X/Y waveform updates verified. Common shot ID unverified.'
        elif wave.get('tune_event_updated') is False:
            quality='No tune event. X/Y waveform updates verified. Common shot ID unverified.'
        elif wave.get('readback_update_verified'):quality='Waveform updates verified. Common shot ID unverified.'
        elif wave.get('fresh_acquisition'):quality=f'Acquisition generation {wave["acquisition_generation"]}' if 'acquisition_generation' in wave else 'New acquisition'
        else:quality='Existing waveform / simulation'
        if wave.get('crate_readbacks'):
            quality+='\n4 crates verified · MODE and TURN'
        self.acquisition_status.setText(f"Read complete {datetime.now():%H:%M:%S}\n{len(wave['names'])} BPM × {len(wave['turns'])} turns\n{quality}")
        self.note.setText('Press Calculate tune / beta to analyze this waveform.')
        import numpy as np
        usable=np.flatnonzero(np.asarray(wave['valid']).all(axis=0))
        if usable.size and self.bpm.currentIndex() not in usable:
            self.bpm.setCurrentIndex(int(usable[0]))
        self.statistics()
        if self.scale_mode.currentData()!='single':self.analyze()
        if self.legacy.checkBoxAutoSave.isChecked():
            path=self.legacy.lineEditANALYSEFILEPATH.text().strip()
            if path:
                destination = Path(path) / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
                try:
                    self.save(str(destination))
                except OSError as exc:
                    self.window.error(f'TBT auto-save failed at {destination}: {exc}')
    def open_qm_reference(self):
        from .tbt_beta_scale import load_qm_reference
        path,_=QFileDialog.getOpenFileName(self,'QM beta measurements from the same optics',
                                           self.window.correction_data_directory(),'JSON (*.json)')
        if not path:return
        try:
            reference=load_qm_reference(Path(path))
        except (OSError,ValueError,TypeError,KeyError,IndexError) as exc:
            self.window.error(f'Cannot use QM beta measurements: {exc}');return
        self.qm_reference=reference
        if self.scale_mode.currentData() in ('qm','compare'):self.change_scale_mode()
        else:self.scale_mode.setCurrentIndex(self.scale_mode.findData('qm'))

    def active_phase_model(self):
        if self.phase_model is not None:return self.phase_model
        return json.loads((HERE/'forms/nominal_phase_optics.json').read_text())

    def change_scale_mode(self,*_):
        mode=self.scale_mode.currentData()
        if mode!='single':self.reference.setChecked(False)
        self.reference.setEnabled(mode=='single')
        self.reference_hint.setVisible(mode=='single')
        if mode in ('qm','compare'):
            ref=self.qm_reference
            text=f"{Path(ref['file']).name} · {ref['optics']}" if ref else 'Open QM measurements from the same optics.'
            if mode=='compare':text+='\nPhase optics: '+self.active_phase_model()['source']
        elif mode=='phase':
            text=self.active_phase_model()['source']
        else:text=''
        self.scale_source.setText(text)
        if self.wave is not None:self.analyze()

    def analyze(self):
        from .tbt_beta_scale import calibrate_tbt,compare_tbt_beta,phase_reference,plot_tbt_comparison
        self.estimate=None
        self.phase_result=None
        mode=self.scale_mode.currentData()
        from Knobs.DRCorrection.tbt import analyze_tbt
        try:
            if self.wave is None:raise ValueError('Read or open a TBT waveform.')
            if mode in ('qm','compare') and self.qm_reference is None:raise ValueError('Open QM beta measurements first.')
            excluded={magnet_name(n) for n in self.window.panels['orbit'].options.excluded_bpms}
            reference=None
            if mode=='single' and self.reference.isChecked():
                axes=(('x','y'),('x',),('y',))[self.reference_planes.currentIndex()]
                reference={axis:dict(bpm=self.bpm.currentText(),beta_m=widget.value())
                           for axis,widget in [('x',self.beta_x),('y',self.beta_y)] if axis in axes}
            estimate=analyze_tbt(self.wave,start_turn=self.start_turn.value(),check_line=True,reference=reference,
                                 excluded_bpms=[n for n in self.wave['names'] if magnet_name(n) in excluded])
            if mode=='single':
                self.estimate=estimate
                self.note.setText(estimate['method']+' · tune aliases in [0.02, 0.48]')
            elif mode=='compare':
                from .sr_beta import save_beta_png
                estimate['beta_comparison']=compare_tbt_beta(estimate,self.qm_reference,self.active_phase_model())
                self.estimate=estimate
                if self.show_comparison_details():
                    save_beta_png(self.window,'tbt_beta_comparison',lambda fig:plot_tbt_comparison(fig,estimate))
            else:
                ref=self.qm_reference if mode=='qm' else phase_reference(estimate,self.active_phase_model())
                calibrate_tbt(estimate,ref)
                self.estimate=estimate
                self.show_scale_details()
            details=[]
            for axis,plane in estimate['planes'].items():
                if not plane['valid']:
                    details.append(axis.upper()+' unavailable · '+plane['reason'])
                    continue
                used=plane['valid_bpms']
                summary=f"{axis.upper()} {plane['tune']:.6f} · {sum(used)} BPMs"
                if [magnet_name(n) for n in estimate['names']]==[f'MB{i}R' for i in range(1,97)]:
                    counts=[int(sum(used[i:i+24])) for i in range(0,96,24)]
                    plane['valid_per_24_bpms']=counts
                    summary+=' · MB 1–24 / 25–48 / 49–72 / 73–96   '+' / '.join(map(str,counts))
                details.append(summary)
            self.note.setText(self.note.text()+'\n'+'\n'.join(details))
        except (OSError,ValueError,TypeError,KeyError,IndexError) as exc:
            self.note.setText(str(exc))
        self.graph.setCurrentIndex(2)
        self.draw()

    def show_scale_details(self):
        from PyQt6.QtWidgets import QTableWidgetItem
        summary=[]
        self.scale_table.setRowCount(0)
        for axis,plane in self.estimate['planes'].items():
            info=plane['amplitude_calibration']
            for ref in info['references']:
                i=self.scale_table.rowCount();self.scale_table.insertRow(i)
                values=[axis.upper(),ref['bpm'],f"{ref['beta_m']:.5g}",f"{ref['amplitude_mm']:.5g}",
                        f"{ref['scale_m_per_mm2']:.5g}",', '.join(ref['inputs'])]
                for j,value in enumerate(values):self.scale_table.setItem(i,j,QTableWidgetItem(value))
            if 'reason' in info:summary.append(f"{axis.upper()}: {info['reason']}")
            else:
                scale,std=info['scale_m_per_mm2'],info['std_m_per_mm2']
                summary.append(f"{axis.upper()}: median scale {scale:.4g} m/mm² · SD {std:.3g} ({std/scale:.1%})"
                               f" · {len(info['references'])} reference BPMs")
        self.note.setText('\n'.join(summary));self.scale_table.resizeColumnsToContents()
        self.scale_table.horizontalHeader().setStretchLastSection(True)

    def show_comparison_details(self):
        import numpy as np
        from PyQt6.QtWidgets import QTableWidgetItem
        comparison=self.estimate['beta_comparison']
        names=self.estimate['names']
        table=self.comparison_table
        table.setRowCount(len(names))
        for i,name in enumerate(names):table.setItem(i,0,QTableWidgetItem(name))
        summary=[]
        has_pairs=False
        for col,axis in [(1,'x'),(5,'y')]:
            methods=[comparison['methods'][k]['planes'][axis] for k in ('qm','phase')]
            desc=[]
            for label,method in zip(('QM','Phase'),methods):
                cal=method['calibration']
                if 'reason' in cal:desc.append(f"{label}: {cal['reason']}")
                else:desc.append(f"{label} {cal['scale_m_per_mm2']:.4g} (SD {cal['std_m_per_mm2']:.3g}, n={len(cal['references'])})")
            summary.append(f"{axis.upper()} scales [m/mm²]: "+' · '.join(desc))
            diff=comparison['differences'][axis]
            has_pairs |= bool(np.isfinite(diff['delta_m']).any())
            columns=[m['beta_m'] for m in methods]+[diff['delta_m'],diff['percent_of_qm']]
            for offset,values in enumerate(columns):
                refs={r['index']:r for r in methods[offset]['calibration']['references']} if offset<2 else {}
                for i in range(len(names)):
                    text='—'
                    if values is not None and np.isfinite(values[i]):
                        text=format(values[i],'+.5g' if offset>=2 else '.5g')
                    item=QTableWidgetItem(text)
                    if i in refs:
                        ref=refs[i]
                        font=item.font();font.setBold(True);item.setFont(font)
                        item.setToolTip(f"Reference β = {ref['beta_m']:.5g} m · scale = {ref['scale_m_per_mm2']:.5g} m/mm²\n"
                                        +', '.join(ref['inputs']))
                    table.setItem(i,col+offset,item)
        table.resizeColumnsToContents()
        self.note.setText('\n'.join(summary+['Δ = phase − QM. Percent is relative to QM.']))
        return has_pairs

    def draw(self,*_):
        scaled=bool(self.estimate and 'scale_reference' in self.estimate)
        self.scale_table.setVisible(scaled and self.graph.currentIndex()==2 and not self.phase_result)
        comparing=bool(self.estimate and 'beta_comparison' in self.estimate and self.graph.currentIndex()==2)
        self.comparison_table.setVisible(comparing)
        if self.wave is None or self.bpm.currentIndex()<0:return
        if comparing:
            from .tbt_beta_scale import plot_tbt_comparison
            plot_tbt_comparison(self.plot.figure,self.estimate)
            self.plot.canvas.draw_idle()
            return
        import numpy as np
        if self.graph.currentIndex()==4:return super().draw()
        figure=self.plot.figure;figure.clear();ax=figure.subplots()
        index=self.bpm.currentIndex();signal=('x','y','tmit')[self.axis.currentIndex()]
        values=np.asarray(self.wave[signal],float)[:,index];view=self.graph.currentIndex()
        if signal!='tmit':values=np.where(np.asarray(self.wave['valid'])[:,index],values,np.nan)
        if view==0:
            ax.plot(self.wave['turns'],values)
            ax.set(title=self.bpm.currentText(),xlabel='Turn',ylabel='Intensity' if signal=='tmit' else signal+' [mm]')
        elif view==1:
            centered=np.nan_to_num(values-np.nanmean(values)) if np.isfinite(values).any() else np.zeros_like(values)
            spectrum=abs(np.fft.rfft(centered*np.hanning(len(values))))
            ax.plot(np.fft.rfftfreq(len(values)),spectrum);ax.set(title=self.bpm.currentText(),xlabel='Fractional tune',ylabel='FFT amplitude')
        elif view==2 and self.phase_result:
            for plane,rows in self.phase_result['planes'].items():
                valid=[r for r in rows if r['valid']]
                ax.scatter([self.wave['names'].index(r['names'][0])+1 for r in valid],[r['beta_m'] for r in valid],label=plane.upper())
            ax.set(xlabel='BPM index',ylabel='Phase beta [m]');ax.legend()
        elif self.estimate:
            absolute=[]
            for plane,color in [('x','black'),('y','red')]:
                r=self.estimate['planes'][plane]
                if not r['valid']:continue
                calibrated=r.get('beta_m') is not None
                if scaled and view==2 and not calibrated:continue
                absolute.append(calibrated)
                y=r['phase_rad'] if view==3 else r['beta_m'] if calibrated else r['relative_beta']
                unit=' rad' if view==3 else ' m' if calibrated else ' relative'
                ax.scatter(np.arange(1,len(self.wave['names'])+1),y,s=14,color=color,label=plane.upper()+unit)
                if scaled and view==2:
                    indices=[row['index'] for row in r['amplitude_calibration']['references']]
                    ax.scatter(np.asarray(indices)+1,np.asarray(y)[indices],s=55,facecolors='none',
                               edgecolors=color,label=plane.upper()+' references')
            ylabel='Phase [rad]' if view==3 else 'Beta [m]' if absolute and all(absolute) else 'Relative beta' if not any(absolute) else 'Beta (units in legend)'
            ax.set(xlabel='BPM index',ylabel=ylabel)
            if ax.has_data():ax.legend()
            else:
                reasons=[]
                for plane,result in self.estimate['planes'].items():
                    diagnostic=result.get('amplitude_calibration',{}) if scaled and view==2 else {}
                    reason=diagnostic.get('reason') or result.get('reason','No valid TBT oscillation.')
                    reasons.append(f"{plane.upper()}: {reason}")
                ax.text(.5,.5,'\n'.join(reasons),transform=ax.transAxes,ha='center',va='center',wrap=True)
        else:ax.text(.5,.5,'Calculate tune / beta first',ha='center',va='center',transform=ax.transAxes)
        ax.grid(alpha=.2);self.plot.canvas.draw_idle()
    def statistics(self):
        if self.wave is None:return
        import numpy as np
        i=self.bpm.currentIndex()
        if i<0:return
        valid=np.asarray(self.wave['valid'],bool)[:,i]
        lines=[]
        for key in ('x','y','tmit'):
            data=np.asarray(self.wave[key],float)[:,i]
            if key!='tmit':data=data[valid]
            if not np.isfinite(data).any():
                lines.append(key+': no valid samples')
            else:lines.append(f'{key}: {np.nanmean(data):.5g} ± {np.nanstd(data):.5g}'+(' mm' if key!='tmit' else ''))
        self.stats.setText('Mean +/- standard deviation\n'+'\n'.join(lines))
    def status(self):
        p=getattr(self.window.backend,'profile',{}).get('tbt',{})
        QMessageBox.information(self,'DRTBT status',self.window.backend.label+'\n'+json.dumps(p.get('acquisition',{}),indent=2))
    def load_phase(self):
        path,_=QFileDialog.getOpenFileName(self,'Independent nominal phase optics','','JSON (*.json)')
        if path:
            try:
                self.phase_model=json.loads(Path(path).read_text());self.window.log('Loaded phase optics: '+path)
                if self.scale_mode.currentData() in ('phase','compare'):self.change_scale_mode()
            except Exception as e:self.window.error(str(e))
    def phase_calculate(self):
        if self.phase_model is None:self.window.error('Load independent nominal phase optics first');return
        if self.scale_mode.currentData()!='single':self.scale_mode.setCurrentIndex(0)
        else:self.analyze()
        if self.estimate is None:return
        try:
            self.phase_result=phase_beta(self.estimate,self.phase_model)
            self.graph.setCurrentIndex(2);self.draw()
        except Exception as e:self.window.error(str(e))
    def sr_beta(self):
        from .sr_beta import SRBetaDialog
        self.sr_dialog=SRBetaDialog(self.window,tbt_panel=self)
        self.sr_dialog.show()
    def model_phase(self):
        def action(progress):
            from .model_optics import phase_calibration
            manager=self.window.service.model_manager
            return phase_calibration(manager.require_current(),manager.optics)
        def done(model):
            self.phase_model=model;self.window.log('Phase optics from independent settings-driven RFTrack model')
            if self.scale_mode.currentData() in ('phase','compare'):self.change_scale_mode()
        self.window.start(action,done,label='Calculate reference phase transport')
    def save(self,path=None):
        if self.wave is None:self.window.error('Read or load a waveform before saving');return
        if not path:path=QFileDialog.getExistingDirectory(self,'Save TBT data and figures',self.window.correction_data_directory())
        if not path:return
        stem=bundle_stem(path,self.wave)
        super().save(path,stem=stem)
        if self.phase_result:(Path(path)/f'{stem}_phase_beta.json').write_text(json.dumps(serial(self.phase_result),indent=2)+'\n')


class TuningSession(DRCorrectionWindow):
    timestamped_bundles = True
    dispersion_panel_type = VerticalDispersionPanel
    rf_pause_changed = pyqtSignal(object,str)
    measurement_trouble = pyqtSignal(object,str,bool,bool)
    ict_recovered = pyqtSignal(object,object)
    def __init__(self,backend,bpm_settings=None):
        super().__init__(backend);self.setWindowTitle('DRTuning — '+backend.label)
        index=self.tabs.indexOf(self.tbt);old=self.tbt;self.tabs.removeTab(index);old.deleteLater()
        self.tbt=TuningTBTPanel(self);self.tabs.addTab(self.tbt,'Turn1024 / TBT beta')
        self.beta_plot_directory=OP_TEMPFILES_DIRECTORY
        self.qmod=QModPanel(self);self.tabs.addTab(self.qmod,'Q modulation')
        from .model_gui import ModelPanel
        self.model_panel=ModelPanel(self);self.tabs.addTab(self.model_panel,'RFTrack model / optics')
        from .emittance_gui import EmittancePanel
        self.emittance_panel=EmittancePanel(self);self.tabs.addTab(self.emittance_panel,'XSR emittance')
        from .emittance_agent_gui import EmittanceAgentPanel
        self.emittance_agent=EmittanceAgentPanel(self);self.tabs.addTab(self.emittance_agent,'Emittance adviser')
        from .beamtime_agent_gui import BeamtimePanel
        self.beamtime_agent=BeamtimePanel(self);self.tabs.addTab(self.beamtime_agent,'Beamtime adviser')
        from .skew_targets_gui import SkewTargetsPanel
        self.skew_targets=SkewTargetsPanel(self);self.tabs.addTab(self.skew_targets,'68-skew current settings')
        from .shift_package_gui import ShiftPackagePanel
        from .trim_xsr_gui import TrimXSRPanel
        self.trim_xsr=TrimXSRPanel(self);self.tabs.addTab(self.trim_xsr,'SD/SF TRIM scan')
        self.shift_package=ShiftPackagePanel(self);self.tabs.addTab(self.shift_package,'68-skew measurement package')
        from .correction_gui import QMDispersionPanel,CouplingPanel
        self.qm_dispersion=QMDispersionPanel(self);self.tabs.insertTab(self.tabs.indexOf(self.panels['dispersion'])+1,self.qm_dispersion,'QM horizontal dispersion')
        self.coupling_panel=CouplingPanel(self);self.tabs.addTab(self.coupling_panel,'Bump scan')
        from .presentation import STYLE,fit_controls,reflow_correction
        self.setStyleSheet(STYLE)
        screen=self.screen().availableGeometry()
        self.resize(min(max(1280,int(.9*screen.width())),1680,screen.width()),
                    min(max(820,int(.9*screen.height())),1080,screen.height()-42))
        default_fixed={n for n in backend.hcorrectors+backend.vcorrectors if magnet_name(n) in ('ZH15R','ZV16R')}
        for mode,panel in self.panels.items():
            panel.options.fixed_actuators=tuple(sorted(set(panel.options.fixed_actuators)|default_fixed))
            if backend.identity.startswith('epics:') or backend.label.startswith('RFTrack'):
                panel.options.adaptive_probe=True
            if backend.identity.startswith('epics:'):
                if mode!='dispersion':panel.options.response_source='rftrack'
                if mode in ('orbit','dispersion'):
                    panel.options.count_h=5 if mode=='orbit' else 10
                    panel.options.count_v=5
            if mode!='dispersion':
                panel.options.orbit_target_snr=5.
                panel.options.bpm_samples=10
                reflow_correction(panel)
        layout=self.centralWidget().layout();layout.removeWidget(self.tabs)
        self.navigation=QTreeWidget()
        self.navigation.setHeaderHidden(True)
        self.navigation.setIndentation(14)
        self.navigation.setMinimumWidth(192)
        self.navigation.setMaximumWidth(235)
        self.tabs.tabBar().hide()
        self.navigation_items={}
        def page(parent,title,panel):
            item=QTreeWidgetItem(parent,[title])
            index=self.tabs.indexOf(panel)
            item.setData(0,Qt.ItemDataRole.UserRole,index)
            self.navigation_items[index]=item
        def section(title):
            item=QTreeWidgetItem(self.navigation,[title])
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsSelectable)
            font=item.font(0);font.setBold(True);item.setFont(0,font)
            return item
        dispersion=section('Dispersion Correction')
        from .hardware import QM_CANDIDATES,QM_MAIN_CANDIDATES
        has_qm=bool(set(QM_CANDIDATES).intersection(getattr(backend,'quadrupoles',{})) or
                    set(QM_MAIN_CANDIDATES).intersection(getattr(backend,'main_quadrupoles',{})))
        if has_qm:
            page(dispersion,'Horizontal',self.qm_dispersion)
        page(dispersion,'Vertical',self.panels['dispersion'])
        dispersion.setExpanded(True)
        if backend.unit('skews')=='A' and callable(getattr(backend,'sample_xsr',None)):
            page(self.navigation,'Bump scan',self.coupling_panel)
        if self.skew_targets.current_control_available:
            if callable(getattr(backend,'sample_xsr',None)):
                page(self.navigation,'SD/SF TRIM scan',self.trim_xsr)
            page(self.navigation,'68-skew current settings',self.skew_targets)
        beta_pages=[]
        if any(callable(getattr(backend,name,None)) for name in ('read_tbt','tbt_acquire','tbt')):
            beta_pages.append(('TBT / beta',self.tbt))
        if self.qmod.points and callable(getattr(backend,'measure_tunes',None)):
            beta_pages.append(('Q modulation',self.qmod))
        if beta_pages:
            beta=section('Beta measurement')
            for title,panel in beta_pages:
                page(beta,title,panel)
        def select_page(item,_previous):
            if item is not None and item.data(0,Qt.ItemDataRole.UserRole) is not None:
                self.tabs.setCurrentIndex(item.data(0,Qt.ItemDataRole.UserRole))
        def select_item(index):
            item=self.navigation_items.get(index)
            if item is not None and item.parent():item.parent().setExpanded(True)
            self.navigation.setCurrentItem(item)
        self.navigation.currentItemChanged.connect(select_page)
        self.tabs.currentChanged.connect(select_item)
        self.tabs.setCurrentWidget(self.qm_dispersion if has_qm else self.panels['dispersion'])
        for panel in (self.qm_dispersion,self.panels['dispersion'],self.coupling_panel):
            fit_controls(panel.splitter)
        content=QSplitter();content.addWidget(self.navigation);content.addWidget(self.tabs);content.setStretchFactor(1,1)
        from PyQt6.QtWidgets import QSizePolicy
        self.tabs.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Ignored)
        content.setSizes([205,1100])
        layout.insertWidget(1,content,1)
        status=QWidget();row=QHBoxLayout(status);row.setContentsMargins(0,0,0,0)
        self.operation_status=QLabel('Ready. Select a tool from the left.');self.operation_status.setWordWrap(True)
        self.operation_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.elapsed_label=QLabel('');row.addWidget(self.operation_status,1);row.addWidget(self.elapsed_label)
        self.rf_safety=QLabel()
        self.rf_safety.setToolTip('LinacOpt RF guard · Klystrons 0–8. Pause at ≤50% of start power. Auto-resume after all nine recover for 3 s.')
        row.addWidget(self.rf_safety)
        self.pause_button.setObjectName('operationPause')
        row.addWidget(self.pause_button)
        self.resume_button=QPushButton('Resume')
        self.resume_button.setEnabled(False)
        self.resume_button.clicked.connect(self.resume_operation)
        row.addWidget(self.resume_button)
        self.save_end_button=QPushButton('Save and end')
        self.save_end_button.clicked.connect(lambda:self.answer_measurement_pause('end'))
        row.addWidget(self.save_end_button)
        self.save_end_button.hide()
        self._measurement_reply=None
        self._ict_auto_pause=False
        self._pause_popup=None
        self._manual_checkpoint=None
        self._response_partial_path=None
        self.measurement_trouble.connect(self.show_measurement_trouble)
        self.ict_recovered.connect(self.resume_recovered_ict)
        self.service.on_response_trouble=self.pause_response_scan
        self.service.on_manual_pause=self.manual_checkpoint_pause
        layout.insertWidget(1,status)
        self.messages.setMaximumHeight(130);self.messages.hide()
        self.log_toggle=QCheckBox('Show detailed log');self.log_toggle.toggled.connect(self.messages.setVisible);layout.insertWidget(layout.count()-1,self.log_toggle)
        self.cancel_button.setText('Cancel / restore');self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel_requested)
        self.progress.setRange(0,100);self.progress.setValue(0)
        self.timer=QTimer(self);self.timer.setInterval(250);self.timer.timeout.connect(self.tick)
        self._failed=False;self._active_label=''
        self._rf_monitor=None
        self._rf_paused=False
        self._rf_popup=None
        self.update_rf_status()
        self.rf_pause_changed.connect(self.show_rf_pause)
        self.tool_actions={}
        for title,tools in (
            ('Measurements',[('68-skew measurement package','shift_package'),('TBT waveform / beta','tbt'),('Q modulation','qmod'),('XSR emittance','emittance')]),
            ('Corrections',[('SD/SF TRIM scan','trim_xsr'),('68-skew current settings','skew_targets'),('COD correction','orbit'),('Vertical dispersion','dispersion'),('QM horizontal dispersion','qm_dispersion'),('Skew correction','skew'),('Local bump / XSR coupling','coupling'),('Emittance adviser','emittance_agent'),('Beamtime adviser','beamtime_agent')]),
            ('Utilities',[('RFTrack model / optics','model'),('Orbit buffers','buffers'),('BPM / magnet selection','selection'),('Delta-f Ramp','frequency_dialog'),('SR / SR2 dispersion fit','sr'),('SR / SR2 beta fit','sr_beta')])):
            menu=self.menuBar().addMenu(title)
            for label,key in tools:
                action=menu.addAction(label);action.triggered.connect(lambda checked=False,k=key:self.open_tool(k))
                self.tool_actions[key]=action
        self.bpm_settings = bpm_settings if bpm_settings is not None else QSettings('ATF', 'DRTuning')
        self.bpm_settings_key = 'excluded_bpms/' + backend.identity
        vertical = self.panels['dispersion']
        options = vertical.options
        self.service.dispersion_exclusions = lambda: options.excluded_bpms
        self.service.matrix_activity = vertical.matrix_activity.emit
        self.service.dispersion_observed = vertical.baseline_observed.emit
        self.qm_dispersion.service.reader.dispersion_exclusions = self.service.dispersion_exclusions
        for plot in (vertical.plot, self.qm_dispersion.plot):
            plot.bpm_clicked.connect(self.toggle_dispersion_bpm)
            plot.save_selection.connect(self.save_bpm_selection)
        saved = self.bpm_settings.value(self.bpm_settings_key, [], type=list)
        self.bpm_defaults_key = 'bpm_defaults_20261215_mb38_mb81/' + backend.identity
        if not self.bpm_settings.contains(self.bpm_defaults_key):
            defaults=DR_DECEMBER_BPMS
            if backend.identity=='epics:ATF_DR' and not self.bpm_settings.contains('bpm_defaults_20261209_mb12/'+backend.identity):
                previous=self.bpm_settings.contains('bpm_defaults_20261209/'+backend.identity)
                defaults=defaults | ({'MB12R'} if previous else DR_SUSPECT_BPMS)
            saved = set(saved) | {n for n in backend.bpm_names if magnet_name(n) in defaults}
        if saved or self.bpm_settings.contains(self.bpm_settings_key):
            self.set_bpm_selection(saved)
        self._active_bump_plot = False
        self._active_dispersion_panel = None
        self._active_qmod_panel = None

    def load_latest_matrices(self):
        from .dispersion_source import latest_matrices
        qm=self.qm_dispersion
        vertical=self.panels['dispersion']
        bump=self.coupling_panel
        directories=(qm.autosave_directory, vertical.data_directory(), bump.run_data_directory)
        options=vertical.calculation_options()
        options.response_source='measured'
        def read_vertical(path):
            data=vertical.read_matrix(path)
            # Matrix-only reuse fits the available columns, even for a partial scan.
            opt=Options(**vars(options))
            opt.fixed_actuators=tuple(set(opt.fixed_actuators) | (set(self.backend.vcorrectors)-set(data['actuators'])))
            issue=self.service.response_reuse_issue(data,opt)
            if issue:raise ValueError(issue)
            return data
        readers=dict(qm=qm.matrix_reader(),vertical=read_vertical,bump=bump.read_matrix)
        def load(progress):
            return latest_matrices(directories,readers,self.service.check_cancel,progress)
        def done(found):
            for coil in ('trim','main'):
                if coil in found:qm.coil_matrices[coil]=found[coil]
            if qm.active_coil in found:qm.select_matrix(*found[qm.active_coil])
            if 'vertical' in found:vertical.select_matrix(*found['vertical'])
            if 'bump' in found:bump.matrix_ready(*found['bump'])
            for key,(_,path) in found.items():self.log(f'{key} response matrix: {path}')
            missing=[key for key in ('trim','main','vertical','bump') if key not in found]
            if missing:self.log('No compatible measured matrix: '+', '.join(missing))
        self.start(load,done,label='Load latest response matrices',show_plot=False)

    def correction_data_directory(self):
        return self.panels['dispersion'].data_directory()

    def toggle_dispersion_bpm(self, name):
        excluded = set(self.panels['dispersion'].options.excluded_bpms)
        self.set_bpm_selection(excluded.symmetric_difference({name}))

    def set_bpm_selection(self, excluded):
        excluded = tuple(n for n in self.backend.bpm_names if n in excluded)
        for panel in self.panels.values():
            panel.options.excluded_bpms = excluded
            panel.invalidate()
        self.correction_selection_changed()

    def save_bpm_selection(self):
        excluded = self.panels['dispersion'].options.excluded_bpms
        self.bpm_settings.setValue(self.bpm_settings_key, list(excluded))
        self.bpm_settings.setValue(self.bpm_defaults_key, True)
        self.bpm_settings.sync()
        if self.bpm_settings.status() != QSettings.Status.NoError:
            message = 'Could not save BPM selection to ' + self.bpm_settings.fileName()
            self.log(message)
            self.statusBar().showMessage(message)
            return
        self.statusBar().showMessage(f'BPM selection saved ({len(excluded)} excluded).', 5000)

    def correction_selection_changed(self):
        if self.tbt.estimate is not None:
            self.tbt.estimate=None
            self.tbt.phase_result=None
            if self.tbt.scale_mode.currentData()!='single':self.tbt.analyze()
            else:
                self.tbt.note.setText('Selection changed. Calculate tune / beta again.')
                self.tbt.draw()
        self.qm_dispersion.invalidate()
        self.coupling_panel.settings_changed()

    def open_tool(self,key):
        if self.task and self.task.isRunning():
            self.log('Measurement running. Wait or cancel first.');return
        if key in self.panels:self.tabs.setCurrentWidget(self.panels[key])
        elif key=='qmod' or key in FAMILIES:
            self.tabs.setCurrentWidget(self.qmod)
            if key in FAMILIES:self.qmod.family_tabs.setCurrentIndex(list(FAMILIES).index(key))
        elif key=='tbt':self.tabs.setCurrentWidget(self.tbt)
        elif key=='model':self.tabs.setCurrentWidget(self.model_panel)
        elif key=='emittance':self.tabs.setCurrentWidget(self.emittance_panel)
        elif key=='trim_xsr':self.tabs.setCurrentWidget(self.trim_xsr)
        elif key=='skew_targets':self.tabs.setCurrentWidget(self.skew_targets)
        elif key=='shift_package':self.tabs.setCurrentWidget(self.shift_package)
        elif key=='emittance_agent':self.tabs.setCurrentWidget(self.emittance_agent)
        elif key=='beamtime_agent':self.tabs.setCurrentWidget(self.beamtime_agent)
        elif key=='qm_dispersion':self.tabs.setCurrentWidget(self.qm_dispersion)
        elif key=='coupling':self.tabs.setCurrentWidget(self.coupling_panel)
        elif key=='sr_beta':self.tabs.setCurrentWidget(self.tbt);self.tbt.sr_beta()
        elif key=='sr':
            data=self.panels['dispersion'].data
            if data is None:self.tabs.setCurrentWidget(self.panels['dispersion']);self.error('Measure dispersion with CALC before SR fit')
            else:self.sr_fit(data)
        else:getattr(self,key)()
    def tick(self):
        self.elapsed_label.setText(f'{time.monotonic()-self._started:.1f} s')
        self.update_rf_status()
    def update_rf_status(self):
        if self._rf_paused:
            state='RF low · paused'
        elif self._rf_monitor is not None:
            guard=self._rf_monitor.guard
            state='Monitoring' if guard is not None and guard.ready else 'Awaiting reference'
        else:
            state='Standby' if getattr(self.backend,'monitor_klystrons',False) else 'Offline'
        self.rf_safety.setText('RF Safety · '+state)
    def cancel_requested(self):
        self.close_pause_popup()
        self.resume_button.setEnabled(False)
        self.coupling_panel.pause_requested=False
        if self.task is not None and self.task.isRunning():
            self.operation_status.setText('Cancel requested. Waiting for the current read / restoration.')
    def error(self,text):
        super().error(text)
        if hasattr(self,'operation_status'):
            self._failed=True
            message=str(text).strip().splitlines()[-1] if str(text).strip() else 'Unknown error'
            self.operation_status.setText('Failed: '+message)
            self.operation_status.setStyleSheet('color:#b42318;font-weight:bold;')
            self.log_toggle.setChecked(True)
            if self.tabs.currentWidget() is self.tbt:self.tbt.acquisition_status.setText('Failed: '+message+'\nSee the detailed log below.')
    def toggle_pause(self):
        if (self._rf_paused or self.task is None or not self.task.isRunning()
                or not self._manual_pause_enabled or self.service.cancel.is_set()
                or self.service.pause_requested.is_set()):return
        if self.tabs.currentWidget() is self.coupling_panel and self._manual_pause_enabled:
            self.coupling_panel.pause_requested=True
            self.service.cancel.set()
            self.pause_button.setEnabled(False)
            self.pause_button.setText('Pausing…')
            self.operation_status.setText('Pause requested · waiting for acquisition and current restoration')
        else:
            super().toggle_pause()
            self.pause_button.setText('Pause')
            self.pause_button.setEnabled(False)
            self.resume_button.setEnabled(True)

    def resume_operation(self):
        if self._measurement_reply is not None:
            if not self._rf_paused and not self._ict_auto_pause:self.answer_measurement_pause('resume')
            return
        if (self._rf_paused or self.task is None or not self.task.isRunning()
                or self.service.cancel.is_set() or not self.service.pause_requested.is_set()):return
        super().toggle_pause()
        self.resume_button.setEnabled(False)
        self.pause_button.setEnabled(True)

    def wait_for_measurement_decision(self,message,*,manual=False,recovery_check=None):
        """Wait on the worker thread while the GUI remains responsive."""
        if QThread.currentThread()==self.thread():
            raise RuntimeError(message)
        reply=Queue(maxsize=1)
        ready=Event() if recovery_check is not None else None
        if recovery_check is not None:
            message+='\nAuto-resume after 5 s of healthy DR ICT updates.'
        self.measurement_trouble.emit(reply,message,manual,recovery_check is not None)
        while not self.service.cancel.is_set():
            try:
                choice=reply.get(timeout=.1)
            except Empty:
                if recovery_check is not None:
                    ready.clear()
                    if recovery_check():
                        ready.set()
                        self.ict_recovered.emit(reply,ready)
                continue
            if choice=='end':raise SaveAndEnd(message)
            return
        raise Cancelled('Measurement cancelled during pause')

    def manual_checkpoint_pause(self,partial):
        message='Operator requested a pause. Probe settings restored.'
        if self._manual_checkpoint is not None:
            self.wait_for_measurement_decision(f'{message}  |  Checkpoint: {self._manual_checkpoint}',manual=True)
        else:
            self.pause_response_scan(partial,message=message,manual=True)

    def pause_response_scan(self,partial,*,message=None,manual=False):
        if self._response_partial_path is None:
            self._response_partial_path=year_directory('DRTuning',time.strftime('%Y'))/f'response_partial_{uuid4().hex}.json'
        partial['status']='paused'
        self._response_partial_path=save_recovery(self._response_partial_path,partial)
        try:
            reason=message or f"{partial['active_magnet']}: {partial['error']}"
            self.wait_for_measurement_decision(f"{reason}  |  Saved: {self._response_partial_path}",manual=manual)
        except SaveAndEnd:
            partial['status']='saved_and_ended'
            save_recovery(self._response_partial_path,partial)
            raise

    def resume_recovered_ict(self,reply,ready):
        if ready.is_set() and reply is self._measurement_reply and self._ict_auto_pause and not self._rf_paused and not self.service.cancel.is_set():
            self.log('DR ICT recovered for 5 s. Continuing from the measurement checkpoint.')
            self.answer_measurement_pause('resume')

    def show_measurement_trouble(self,reply,message,manual=False,auto_ict=False):
        if self.service.cancel.is_set():return
        if manual and not self.service.pause_requested.is_set():
            reply.put_nowait('resume')
            return
        self._measurement_reply=reply
        self._ict_auto_pause=auto_ict
        self._measurement_reason=message
        self.log('Measurement paused: '+message)
        self.operation_status.setText('Paused · '+message)
        if self.tabs.currentWidget() is self.tbt:self.tbt.acquisition_status.setText('Paused · '+message)
        self.pause_button.setEnabled(False)
        self.resume_button.setEnabled(not self._rf_paused and not auto_ict)
        self.save_end_button.show()
        self.close_pause_popup()
        box=QDialog(self)
        box.setWindowTitle('DRTuning · Measurement paused')
        layout=QVBoxLayout(box)
        title=QLabel(self._active_label)
        title.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(title)
        detail=QLabel(message.replace('  |  ','\n'))
        detail.setTextFormat(Qt.TextFormat.PlainText)
        detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        detail.setWordWrap(True)
        layout.addWidget(detail)
        buttons=QHBoxLayout()
        resume=QPushButton('Resume')
        resume.setObjectName('popupResume')
        resume.setEnabled(self.resume_button.isEnabled())
        resume.clicked.connect(self.resume_operation)
        end=QPushButton('Save and end')
        end.clicked.connect(self.save_end_button.click)
        buttons.addWidget(resume)
        buttons.addWidget(end)
        layout.addLayout(buttons)
        self._pause_popup=box
        box.show()
        box.raise_()
        box.activateWindow()

    def close_pause_popup(self):
        if self._pause_popup is not None:
            self._pause_popup.hide()
            self._pause_popup.deleteLater()
            self._pause_popup=None

    def answer_measurement_pause(self,choice):
        if self._measurement_reply is None:return
        self.close_pause_popup()
        reply,self._measurement_reply=self._measurement_reply,None
        self._ict_auto_pause=False
        self.resume_button.setEnabled(False)
        self.save_end_button.hide()
        self.pause_button.setEnabled(choice=='resume' and self._manual_pause_enabled and not self._rf_paused)
        self.operation_status.setText('Checking measurement conditions…' if choice=='resume' else 'Finishing with saved data…')
        reply.put_nowait(choice)

    def show_rf_pause(self,monitor,reason):
        if self._rf_monitor is not monitor:
            return
        if self._rf_popup is not None:
            self._rf_popup.close()
            self._rf_popup.deleteLater()
            self._rf_popup=None
        self._rf_paused=bool(reason)
        if self._pause_popup is not None:
            self._pause_popup.findChild(QPushButton,'popupResume').setEnabled(not self._rf_paused and not self._ict_auto_pause and not self.service.cancel.is_set())
        self.update_rf_status()
        if not reason:
            manual=self.service.pause_requested.is_set()
            if self._measurement_reply is not None:
                self.operation_status.setText('Paused · '+self._measurement_reason)
                self.pause_button.setText('Pause')
                self.pause_button.setEnabled(False)
                self.resume_button.setEnabled(not self.service.cancel.is_set() and not self._ict_auto_pause)
                self.log('RF recovered. Waiting for DR ICT recovery.' if self._ict_auto_pause else 'RF recovered. Measurement awaits Resume or Save and end.')
                return
            self.operation_status.setText('RF recovered. Manual pause requested.' if manual else 'RF recovered. Continuing measurement.')
            bump=self._manual_pause_enabled and self.tabs.currentWidget() is self.coupling_panel
            self.pause_button.setText('Pause bump scan' if bump else 'Pause')
            self.pause_button.setEnabled(self._manual_pause_enabled and not manual and not self.service.cancel.is_set())
            self.resume_button.setEnabled(manual and not self.service.cancel.is_set())
            self.log('RF power pause resumed.')
            return
        self.operation_status.setText('RF power low. Measurement paused.')
        self.log('RF power pause: '+reason)
        self.pause_button.setText('RF paused')
        self.pause_button.setEnabled(False)
        self.resume_button.setEnabled(False)
        from Knobs.rf_power_popup import show_power_pause
        self._rf_popup=show_power_pause(self,reason)

    def start(self,action,finished,label=None,pausable=False,*,show_plot=True,monitor_rf=True,manual_checkpoint=None):
        if self.task is not None and self.task.isRunning():
            self.log('An operation is running. Wait for completion or cancel.');return
        self.prepare_pause(pausable)
        self._manual_checkpoint=manual_checkpoint
        self._response_partial_path=None
        self._saved_and_ended=False
        bump_pause=pausable and self.tabs.currentWidget() is self.coupling_panel
        self.pause_button.setToolTip('Interrupt acquisition, restore temporary currents, then resume or save and end.'
                                     if bump_pause else 'Pause at the next measurement checkpoint.')
        if bump_pause:self.pause_button.setText('Pause bump scan')
        self._failed=False;self._started=time.monotonic();self._active_label=label or self.tabs.tabText(self.tabs.currentIndex())
        self.operation_status.setStyleSheet('color:#175c91;font-weight:bold;')
        self.operation_status.setText(self._active_label+': working...');self.log(self._active_label+': started')
        self.service.cancel.clear()
        active_panel=self.tabs.currentWidget()
        if show_plot and (active_panel in (self.panels['dispersion'],self.qm_dispersion) or bump_pause):
            active_panel.splitter.views.setCurrentIndex(1)
        if active_panel in (self.panels['dispersion'],self.qm_dispersion):
            active_panel.matrix_progress.hide()
            self._active_dispersion_panel=active_panel
            active_panel.splitter.widget(0).setEnabled(False)
        elif bump_pause:
            self._active_bump_plot=True
            active_panel.splitter.widget(0).setEnabled(False)
        elif active_panel is self.qmod and active_panel.result_tabs.currentWidget() is active_panel.tune_diagram:
            self._active_qmod_panel=active_panel
            self.qmod.set_measurement_busy(True)
            self._locked_navigation=[item for index,item in self.navigation_items.items()
                                     if self.tabs.widget(index) is not self.qmod and not item.isDisabled()]
            for item in self._locked_navigation:item.setDisabled(True)
            self.tabs.tabBar().setEnabled(False)
        else:
            self.tabs.setEnabled(False)
        self.navigation.setEnabled(self._active_qmod_panel is not None);self.cancel_button.setEnabled(True)
        self.progress.setRange(0,0);self.timer.start();self.tick()
        self._manual_pause_enabled=pausable
        if monitor_rf and getattr(self.backend,'monitor_klystrons',False):
            from .power_pause import PowerPause
            self._rf_monitor=PowerPause(self.service.cancel,self.rf_pause_changed.emit)
            work=action
            monitor=self._rf_monitor
            action=lambda progress:monitor.run(work,progress)
        def measurement(progress):
            try:return action(progress)
            except SaveAndEnd as ended:return ended
        self.task=Task(measurement,getattr(self.backend,'ramp',None))
        self.task.message.connect(self.log)
        def done(result):
            try:
                if isinstance(result,SaveAndEnd):
                    self._saved_and_ended=True
                    self.operation_status.setText('Saved and ended · '+str(result))
                    self.log(self.operation_status.text())
                    return
                finished(result)
                if not self._failed and not self.coupling_panel.pause_requested:
                    self.operation_status.setText(self._active_label+': complete');self.operation_status.setStyleSheet('color:#166534;font-weight:bold;')
            except Exception:self.error(traceback.format_exc())
        self.task.result.connect(done);self.task.failure.connect(self.error)
        self.task.progress.connect(self.show_progress);self.task.finished.connect(self.task_finished);self.task.start()
    def show_progress(self,value,message):
        self.progress.setRange(0,100);self.progress.setValue(value)
        pending=' [Pause requested]' if self.service.pause_requested.is_set() and not self.service.paused.is_set() else ''
        summary=None
        magnet=re.search(r'QM\d+R\.\d+',message)
        if message.startswith('BPM validity:'):
            summary=f'{magnet[0]}: measuring response' if magnet else 'QM dispersion: measuring baseline'
        elif message.startswith('QM probe:') and magnet:
            phase=('reducing probe and retrying' if 'rejected at' in message else
                   'response below target' if 'below target' in message else
                   'response acquired' if message.endswith('accepted') else 'measuring response')
            summary=f'{magnet[0]}: {phase}'
        elif message.startswith('SKIP QM probe:'):
            summary=f'{magnet[0]}: skipped' if magnet else 'QM probe skipped'
        elif message.startswith('QM dispersion response ') and magnet:
            count=re.search(r'\(\d+/\d+\)',message)
            summary=f'{magnet[0]}: complete'+(' '+count[0] if count else '')
        elif message.startswith('Resume:') and 'QM responses retained' in message:
            summary=message
        elif message.startswith(('Resume:','Tune acquisition / tune constraints skipped;')):
            summary='QM dispersion: measuring baseline'
        elif message.startswith('QM proposal ready;'):
            summary='QM dispersion: ready to apply'
        elif message.startswith('Recalculated from measured response;'):
            summary='QM dispersion: recalculated'
        elif message.startswith('QM correction set;'):
            summary='QM correction applied; dispersion checked'
        elif message.startswith('No QM response reaches the target signal/noise ratio;'):
            summary='QM dispersion: S/N below target'
        if not self.coupling_panel.pause_requested and self._measurement_reply is None:
            self.operation_status.setText((summary or self._active_label+': '+message)+pending)
        if message.startswith(('SKIP ','PAUSED:','RESUMED:','BPM validity:','QM probe:','Resume:')):self.log(message)
    def task_finished(self):
        self.close_pause_popup()
        self._measurement_reply=None
        self._ict_auto_pause=False
        self.save_end_button.hide()
        if self._active_bump_plot:
            self.coupling_panel.splitter.widget(0).setEnabled(True)
            self._active_bump_plot=False
        if self._active_dispersion_panel is not None:
            self._active_dispersion_panel.matrix_progress.finish(self._failed or self._saved_and_ended)
            self._active_dispersion_panel.splitter.widget(0).setEnabled(True)
            self._active_dispersion_panel=None
        if self._active_qmod_panel is not None:
            self.qmod.set_measurement_busy(False)
            for item in self._locked_navigation:item.setDisabled(False)
            self._active_qmod_panel=None
            self.tabs.tabBar().setEnabled(True)
        self._rf_monitor=None
        self._rf_paused=False
        if self._rf_popup is not None:
            self._rf_popup.close()
            self._rf_popup.deleteLater()
            self._rf_popup=None
        self.prepare_pause(False)
        self.resume_button.setEnabled(False)
        self.timer.stop();self.tick();self.tabs.setEnabled(True);self.navigation.setEnabled(True);self.cancel_button.setEnabled(False)
        final_progress=self.progress.value() if self._saved_and_ended else (0 if self._failed else 100)
        self.progress.setRange(0,100);self.progress.setValue(max(0,final_progress))
        for panel in self.panels.values():panel.refresh()
        action=self.coupling_panel.after_task
        self.coupling_panel.after_task=None
        if action is not None:QTimer.singleShot(0,action)
    def hardware_checklist(self):
        from Knobs.DRCorrection.backends import profile_issues
        p=getattr(self.backend,'profile',None)
        if p is None:
            QMessageBox.information(self,'Interface settings',self.backend.label+'\nNo live hardware profile is used.');return
        issues=profile_issues(p)
        text='Profile: '+p.get('profile_name',p.get('machine_id','custom'))+'\n'
        text+='\n'.join(issues) if issues else 'Configuration structure is valid. PV connections are checked during measurement.'
        QMessageBox.information(self,'Active hardware profile',text)
    def closeEvent(self,event):
        if self.task is not None and self.task.isRunning():
            self.service.cancel.set();self.log('Waiting for restoration');event.ignore();return
        bump=self.coupling_panel
        if bump.manual_geometry is not None:
            target=bump.manual_geometry['target']
            reply=QMessageBox.question(self,'Manual bump',f'{target}: close with the present corrector settings? '
                                       'Choose No to return to the manual Reset control.',
                                       QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)
            if reply!=QMessageBox.StandardButton.Yes:
                self.tabs.setCurrentWidget(bump);bump.splitter.views.setCurrentIndex(0);event.ignore();return
        super().closeEvent(event)


class DRTuningWindow(QDialog):
    """Select an interface first, then open the shared tuning window."""
    def __init__(self):
        super().__init__();self.session=None;self.task=None
        self.setWindowTitle('DRTuning — Select an Interface');self.resize(480,300)
        from Knobs.DRCorrection.input_guard import protect_settings_from_wheel
        from .presentation import STYLE
        from PyQt6.QtWidgets import QRadioButton,QButtonGroup,QDialogButtonBox,QFormLayout
        protect_settings_from_wheel(self);self.setStyleSheet(STYLE)
        layout=QVBoxLayout(self);layout.setSpacing(12)
        layout.addWidget(QLabel('ATF DR — Choose an interface:'))
        self.interface_group=QButtonGroup(self);self.interface_buttons={}
        for name in ('RFTrack','Machine (EPICS)','Stored DR (200 ms)','DEMO'):
            radio=QRadioButton(name);self.interface_group.addButton(radio)
            self.interface_buttons[name]=radio;layout.addWidget(radio)
        self.interface_buttons['RFTrack'].setChecked(True)
        stamp = time.strftime('%Y%m%d_%H%M%S')
        stored_dir = year_directory('StoredDR', stamp[:4]) / f'{stamp}_{uuid4().hex[:8]}'
        self.directory=QLineEdit(str(stored_dir))
        self.stored_options=QWidget();form=QFormLayout(self.stored_options)
        form.addRow('Stored DR directory',self.directory);layout.addWidget(self.stored_options)
        self.stored_options.hide()
        self.interface_buttons['Stored DR (200 ms)'].toggled.connect(self.stored_options.setVisible)
        self.status=QLabel('Select an interface and press OK.');self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse);layout.addWidget(self.status)
        self.button_box=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        self.button_box.accepted.connect(self.connect_backend);self.button_box.rejected.connect(self.reject)
        self.connect_button=self.button_box.button(QDialogButtonBox.StandardButton.Ok)
        self.connect_button.setDefault(True);layout.addWidget(self.button_box)
    def connect_backend(self):
        if self.session or (self.task and self.task.isRunning()):return
        selection=self.interface_group.checkedButton().text();directory=self.directory.text()
        self.connect_button.setEnabled(False)
        for radio in self.interface_buttons.values():radio.setEnabled(False)
        self.directory.setEnabled(False);self.status.setText('Preparing '+selection+'…')
        def initialize(_):
            if selection=='RFTrack':
                from .rftrack import RFTrackBackend
                return RFTrackBackend()
            if selection.startswith('Machine'):
                return epics.LiveBackend(load_hardware_profile())
            if selection.startswith('Stored'):return StoredBackend(Path(directory))
            return DemoBackend()
        self.task=Task(initialize);self.task.result.connect(self.connected);self.task.failure.connect(self.failed);self.task.start()
    def connected(self,backend):
        try:self.session=TuningSession(backend)
        except Exception as e:
            backend.close();self.failed(str(e));return
        # Show the main window before closing the selector, so Qt always has
        # a visible window and closing the main window exits normally.
        self.session.show();self.accept()
    def failed(self,error):
        self.status.setText(error);self.connect_button.setEnabled(True);self.directory.setEnabled(True)
        for radio in self.interface_buttons.values():radio.setEnabled(True)
    def reject(self):
        if self.task and self.task.isRunning():
            self.status.setText('Preparing the interface. Wait for completion before closing.');return
        super().reject()
    def closeEvent(self,event):
        if self.task and self.task.isRunning():
            self.status.setText('Preparing the interface. Wait for completion before closing.');event.ignore()
        else:super().closeEvent(event)
