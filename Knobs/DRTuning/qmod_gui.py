"""Resizable five-point Q modulation workspace with a selected-magnet table."""
from datetime import datetime
import json
from pathlib import Path
from uuid import uuid4
import numpy as np
from PyQt6.QtCore import QSettings, pyqtSignal
from PyQt6.QtWidgets import QCheckBox,QTableWidgetItem,QWidget,QVBoxLayout,QHBoxLayout,QScrollArea,QPushButton,QComboBox,QLabel,QDoubleSpinBox,QInputDialog,QFileDialog
from Knobs.DRCorrection.gui import Plot
from Knobs.DRCorrection.core import Cancelled,serial
from .presentation import button
from .optics import fit_qmod,QModService
from .qmod_history import latest_measurements, measured_range
from .qmod_xsr import DEFAULT_BETA_RELATIVE_ERROR, MIN_ICT_FRACTION, batch_sr_beta, read_qmod_results, run_batch
from .sr_beta import SRBetaView,save_beta_png,fit_imported_qm
from .qmod_reference import BATCH_TARGETS, FAMILY_TARGETS, PRESETS
from .qm_checkpoint import SaveAndEnd, save_recovery
from .tune_diagram import TuneDiagram
from .tune_resonance import DEFAULT_RESONANCE_ORDER, DEFAULT_TUNE_CLEARANCE

HERE=Path(__file__).resolve().parent
FAMILIES={'qf1':('QF1R',28),'qf2':('QF2R',26),'qm1':('QMTRIM1',23),'qm2':('QMTRIM2',23)}


class QModPanel(QWidget):
    tune_measured = pyqtSignal(str, float, object)
    fit_points = pyqtSignal(str, object)
    magnet_finished = pyqtSignal(object)
    def __init__(self,window):
        super().__init__();self.window=window;self.sessions={};self.enabled={};self.points={}
        from types import SimpleNamespace
        from PyQt6.QtCore import Qt
        from PyQt6.QtWidgets import QTableWidget,QSplitter,QGridLayout,QTabWidget,QTabBar
        from .presentation import group,table_style
        self.skipped={}
        self.previous_ranges={}
        self.history_settings=QSettings('ATF','DRTuning')
        self.history_directory_key='qmod/history_directory/'+window.backend.identity
        self.measurement_busy=False
        self.live_rows={}
        self.fit_points.connect(self.show_live_points)
        self.magnet_finished.connect(self.show_magnet_result)
        self.form=SimpleNamespace()
        layout=QVBoxLayout(self)
        box,v=group('Beta scan with ICT and tune checks');layout.addWidget(box)
        self.batch_controls=box
        self.guarded_scan=all(callable(getattr(window.backend,attr,None)) for attr in
                              ('metadata','restore_quadrupole_current','validate_tune_measurement'))
        self.batch_scope=QComboBox()
        self.batch_scope.addItem('Enabled in this family','family')
        self.batch_scope.addItem('All families: enabled trims','all')
        form=QGridLayout()
        def field(row,col,title,widget):
            form.addWidget(QLabel(title),row,col);form.addWidget(widget,row,col+1)
        field(0,0,'Batch targets',self.batch_scope)
        self.batch_span=QDoubleSpinBox()
        self.batch_span.setRange(.001,100.);self.batch_span.setDecimals(3);self.batch_span.setValue(4.)
        field(0,2,'Batch full span [A]',self.batch_span)
        self.tune_clearance=QDoubleSpinBox()
        self.tune_clearance.setDecimals(4);self.tune_clearance.setRange(.0001,.1)
        self.tune_clearance.setSingleStep(.0005);self.tune_clearance.setValue(DEFAULT_TUNE_CLEARANCE)
        self.tune_clearance.setToolTip('Minimum perpendicular distance in fractional tune units from the selected resonance lines.')
        self.resonance_order=QComboBox()
        for order in (3,4):self.resonance_order.addItem(f'Orders 1–{order}',order)
        self.resonance_order.setCurrentIndex(self.resonance_order.findData(DEFAULT_RESONANCE_ORDER))
        field(1,0,'Guarded orders',self.resonance_order)
        field(1,2,'Tune clearance',self.tune_clearance)
        self.fit_error=QDoubleSpinBox()
        self.fit_error.setRange(.1,100.);self.fit_error.setSuffix(' %')
        self.fit_error.setValue(100*DEFAULT_BETA_RELATIVE_ERROR)
        field(2,0,'Max β fit error',self.fit_error)
        self.use_history=QCheckBox('Start from last measured range')
        self.use_history.setChecked(True)
        self.use_history.setToolTip('Use the last successful five-point excursion relative to today’s starting current. Clear to use the entered span or XSR presets.')
        form.addWidget(self.use_history,2,2,1,2);v.addLayout(form)
        self.batch_button=button('Measure enabled trims',self.scan_enabled_batch,True)
        self.batch_button.setEnabled(self.guarded_scan)
        self.xsr_batch_button=button('Measure XSR presets / fit XSR beta',self.scan_xsr_batch)
        self.xsr_batch_button.setToolTip('Scan enabled QM3R.2–QM7R.2 and fit beta at the XSR source.')
        self.xsr_batch_button.setEnabled(self.guarded_scan)
        actions=QHBoxLayout();v.addLayout(actions);actions.addWidget(self.batch_button);actions.addWidget(self.xsr_batch_button)
        actions.addWidget(button('Open beta results…',self.load))
        self.xsr_status=QLabel(f'Five points per trim. Minimum ICT: {MIN_ICT_FRACTION:.0%} of its starting value.')
        self.xsr_status.setWordWrap(True);v.addWidget(self.xsr_status)
        box,v=group('1. Magnet and scan range');layout.addWidget(box);self.single_controls=box
        row=QHBoxLayout();v.addLayout(row)
        self.selected=QComboBox();self.selected.setMinimumWidth(130);row.addWidget(QLabel('Magnet'));row.addWidget(self.selected)
        self.span=QDoubleSpinBox();self.span.setRange(.0001,100.);self.span.setDecimals(4);self.span.setSuffix(' A');row.addWidget(QLabel('Full span'));row.addWidget(self.span)
        self.scan_button=button('Scan 5 points / restore',self.scan,True);row.addWidget(self.scan_button);row.addStretch()
        self.note=QLabel('Scan changes the selected magnet current. Editing table values changes recorded data only.');self.note.setWordWrap(True);v.addWidget(self.note)
        self.range_note=QLabel();self.range_note.setWordWrap(True);v.addWidget(self.range_note)
        split=QSplitter();layout.addWidget(split,1)
        self.summary=QTableWidget(0,4);self.summary.setHorizontalHeaderLabels(['Magnet','Use','βx [m]','βy [m]']);table_style(self.summary);self.summary.verticalHeader().hide()
        listing=QWidget()
        left=QVBoxLayout(listing);left.setContentsMargins(0,0,0,0)
        self.family_tabs=QTabBar();self.family_tabs.setExpanding(False)
        left.addWidget(self.family_tabs);left.addWidget(self.summary)
        split.addWidget(listing)
        detail=QWidget();right=QVBoxLayout(detail);split.addWidget(detail);split.setStretchFactor(1,1)
        self.result_tabs=QTabWidget();right.addWidget(self.result_tabs)
        box,v=group('2. Five-point data');self.result_tabs.addTab(box,'Five-point data')
        self.point_table=QTableWidget(5,5);self.point_table.setHorizontalHeaderLabels(['Use','Current [A]','Tune X','Tune Y','Read']);table_style(self.point_table)
        self.point_table.setVerticalHeaderLabels([str(i) for i in range(1,6)]);self.point_table.setMinimumHeight(240);v.addWidget(self.point_table)
        self.point_table.cellDoubleClicked.connect(self.edit_selected)
        hint=QLabel('Double-click a value to edit it. Read captures the current and tunes.');hint.setWordWrap(True);v.addWidget(hint)
        row=QHBoxLayout();v.addLayout(row)
        self.form.pushButtonCALC=button('Fit beta (CALC)',self.calculate);row.addWidget(self.form.pushButtonCALC)
        self.form.pushButtonCALC_2=button('Save results',self.save);row.addWidget(self.form.pushButtonCALC_2)
        row.addWidget(button('SR beta fit from Q modulation',self.sr_beta))
        self.data_actions=[row.itemAt(i).widget() for i in range(row.count())]
        self.plot=Plot();self.result_tabs.addTab(self.plot,'Tune fits')
        tune_source=getattr(window.backend,'profile',{}).get('qmod_tunes',{})
        self.tune_diagram=TuneDiagram(vertical_readback_is_complement=tune_source.get('mode')=='pvs')
        self.resonance_order.currentIndexChanged.connect(lambda _:self.tune_diagram.set_resonance_order(self.resonance_order.currentData()))
        self.result_tabs.addTab(self.tune_diagram,'Tune diagram')
        self.xsr_view=None
        self.tune_measured.connect(self.tune_diagram.show_point)
        self.result_tabs.currentChanged.connect(self.prepare_diagram)
        catalog=getattr(window.backend,'quadrupoles',{})
        self.groups={};self.last_selection={};self.single_spans={}
        self.family=None
        for family,(key,_) in FAMILIES.items():
            names=[name for name,entry in catalog.items() if entry['family']==key]
            self.groups[family]=names
            index=self.family_tabs.addTab({'qm1':'QM .1','qm2':'QM .2'}.get(family,key))
            self.family_tabs.setTabToolTip(index,f'{key} · {len(names)} configured magnets')
            self.family_tabs.setTabData(index,family)
            self.family_tabs.setTabEnabled(index,bool(names))
            self.single_spans[family]=4. if family!='qm2' and self.guarded_scan else .02
            for name in names:
                self.enabled[name]=True
                self.points[name]=self.empty_points()
        from Knobs.data_paths import DRTUNING_DIRECTORY
        roots=[DRTUNING_DIRECTORY]
        extra=self.history_settings.value(self.history_directory_key,'',type=str)
        if extra:roots.append(Path(extra))
        latest=latest_measurements(roots,self.points,window.backend.label,window.backend.identity)
        for name,(record,seed) in latest.items():
            self.previous_ranges[name]=seed
            self.sessions[name]=record
            self.points[name]=[dict(row) for row in record['rows']]
        for family,names in self.groups.items():
            self.last_selection[family]=next((i for i,n in enumerate(names) if n in latest),0)
        self.use_history.toggled.connect(self.update_range_note)
        self.selected.currentIndexChanged.connect(self.select_magnet)
        self.summary.cellClicked.connect(lambda r,c:self.selected.setCurrentIndex(r))
        split.setSizes([self.family_tabs.sizeHint().width()+24,710])
        self.family_tabs.currentChanged.connect(self.change_family)
        first=next((i for i in range(self.family_tabs.count()) if self.family_tabs.isTabEnabled(i)),0)
        if latest:
            first=next(i for i,names in enumerate(self.groups.values()) if any(n in latest for n in names))
            self.xsr_status.setText(f'Loaded the latest five-point measurements for {len(latest)} trims.')
        self.family_tabs.setCurrentIndex(first)
        if self.family is None:self.change_family(first)
        if latest:self.result_tabs.setCurrentWidget(self.plot)

    @staticmethod
    def empty_points():
        return [dict(used=True,current_A=None,tunes=[None,None]) for _ in range(5)]

    def change_family(self,index):
        if self.family is not None:
            self.last_selection[self.family]=self.selected.currentIndex()
            self.single_spans[self.family]=self.span.value()
        self.family=self.family_tabs.tabData(index)
        names=self.groups[self.family]
        self.rows=dict(enumerate(names,1))
        self.selected.blockSignals(True)
        self.selected.clear();self.selected.addItems(names)
        if names:self.selected.setCurrentIndex(self.last_selection.get(self.family,0))
        self.selected.blockSignals(False)
        self.summary.setRowCount(len(names))
        self.span.setValue(self.single_spans[self.family])
        self.scan_button.setEnabled(bool(names) and not self.measurement_busy)
        self.batch_scope.setItemText(0,self.family_tabs.tabText(index)+' enabled trims')
        self.select_magnet()

    def prepare_diagram(self,*_):
        if self.result_tabs.currentWidget() is self.tune_diagram and not hasattr(self.tune_diagram,'points'):
            self.tune_diagram.reset()
        elif self.result_tabs.currentWidget() is self.plot:
            self.draw_selected()

    def start_diagram(self):
        self.tune_diagram.reset()
        self.result_tabs.setCurrentWidget(self.tune_diagram)

    def set_measurement_busy(self,busy):
        self.measurement_busy=busy
        for widget in (self.batch_controls,self.span,*self.data_actions):
            widget.setEnabled(not busy)
        self.scan_button.setEnabled(bool(self.rows) and not busy)
        if not busy:
            for name,rows in self.live_rows.items():
                if rows:self.retain_partial_points(name,rows)
            self.live_rows.clear()
        self.select_magnet()

    def retain_partial_points(self,name,rows):
        if name in self.points:
            self.points[name]=list(rows[:5])+self.empty_points()[len(rows):]
            self.sessions.pop(name,None)
            self.skipped.pop(name,None)

    def scan_enabled_batch(self):
        group=BATCH_TARGETS if self.batch_scope.currentData()=='all' else FAMILY_TARGETS[self.family]
        self.start_guarded_scan([n for n in group if self.enabled.get(n)],self.batch_span.value())

    def scan_xsr_batch(self):
        targets=[n for n in PRESETS if self.enabled.get(n)]
        self.start_guarded_scan(targets,None,fit_xsr=True)

    def beta_fit_options(self):
        return dict(previous_ranges=self.previous_ranges.copy() if self.use_history.isChecked() else {},
                    tune_clearance=self.tune_clearance.value(),max_relative_error=self.fit_error.value()/100,
                    max_order=self.resonance_order.currentData(),on_trouble=self.window.wait_for_measurement_decision)

    def start_guarded_scan(self,targets,span,*,fit_xsr=False):
        if not targets:
            self.window.error('Select at least one enabled beta scan trim.');return
        self.clear_xsr_view()
        self.start_diagram()
        if targets[0] in self.rows.values():self.selected.setCurrentText(targets[0])
        from datetime import datetime
        from Knobs.data_paths import DRTUNING_DIRECTORY
        options=self.beta_fit_options()
        options['pause_requested']=self.window.service.pause_requested
        stamp=datetime.now()
        dest=DRTUNING_DIRECTORY/f'{stamp:%Y}'/f'qmod_xsr_{stamp:%Y%m%d_%H%M%S_%f}.json'
        def work(progress):
            progress(0,f'Checking ICT and supplies. Saving to {dest}')
            return run_batch(self.window.backend,self.window.service.cancel,dest,progress,on_tune=self.tune_measured.emit,on_magnet=self.magnet_finished.emit,on_points=self.fit_points.emit,targets=targets,full_span_A=span,use_presets=fit_xsr,fit_xsr=fit_xsr,**options)
        def done(data):
            self.show_batch(data,update_magnets=False)
            self.window.log(f"Beta measurements saved to {data.get('recovery_file',dest)}")
        self.window.start(work,done,label=f'Beta scan: {len(targets)} trims',show_plot=False,pausable=True)
    def show_live_points(self,name,rows):
        if name not in self.points:return
        self.live_rows[name]=rows
        if self.selected.currentText()==name:
            self.refresh_points()
            if self.result_tabs.currentWidget() is self.plot:self.draw_selected()

    def show_magnet_result(self,record,*,autosave=True):
        name=record['name']
        if name not in self.points:return
        self.live_rows.pop(name,None)
        if record.get('status')=='skipped':
            self.sessions.pop(name,None)
            self.skipped[name]=record['reason']
            self.points[name]=self.empty_points()
            if name in self.rows.values():self.select_magnet()
        else:
            self.received(record,select=False,autosave=autosave)

    def show_batch(self,data,*,update_magnets=True,autosave=True):
        sessions=data['sessions']
        skipped=data.get('skipped',[])
        if update_magnets:
            for record in [*sessions,*skipped]:self.show_magnet_result(record,autosave=autosave)
            complete={r['name'] for r in [*sessions,*skipped]}
            if data.get('status')!='complete':
                for attempt in data.get('attempts',[]):
                    if attempt['name'] not in complete and attempt.get('rows'):
                        self.retain_partial_points(attempt['name'],attempt['rows'])
                self.select_magnet()
        count=len(data.get('targets',PRESETS))
        messages=[f"Measured {len(sessions)}/{count} trims."] if count else []
        if skipped:messages.append('Skipped '+', '.join(r['name'] for r in skipped)+'.')
        if data.get('status')=='saved_and_ended':messages.append('Saved and ended.')
        elif data.get('status')=='paused':messages.append('Paused. '+data.get('pause_reason',''))
        elif data.get('status')!='complete':messages.append(f"Interrupted. {data.get('error','')}")
        if not data.get('fit_xsr',True):
            self.clear_xsr_view()
            self.xsr_status.setText(' '.join(messages))
            return
        try:
            results=batch_sr_beta(data)
            note=None
        except ValueError as exc:
            results=None
            note=str(exc)
        if results:
            self.displayed_batch=data
            if self.xsr_view is None:
                self.xsr_view=SRBetaView();self.result_tabs.addTab(self.xsr_view,'XSR beta fit')
            monitor_summary=self.xsr_view.show_fit(results)
            if autosave:self.xsr_view.save_temp(self.window,results)
            self.result_tabs.setCurrentWidget(self.xsr_view)
            if self.measurement_busy:self.window.tabs.setCurrentWidget(self)
            self.window.latest_sr_beta=serial(results)
            messages.append(monitor_summary+' · '+self.xsr_view.fit_method.text())
        else:
            self.clear_xsr_view()
            if note:messages.append(note)
            elif len(sessions)<3:messages.append('XSR fit needs at least three measured trims.')
        self.xsr_status.setText(' '.join(messages))
    def clear_xsr_view(self):
        self.displayed_batch=None
        if self.xsr_view is not None:
            self.result_tabs.removeTab(self.result_tabs.indexOf(self.xsr_view))
            self.xsr_view.deleteLater()
            self.xsr_view=None

    def selected_row(self):return self.selected.currentIndex()+1
    def sr_beta(self):
        from .sr_beta import SRBetaDialog
        sessions={n:s for n,s in self.sessions.items() if self.enabled[n]}
        if len(sessions)<3:self.window.error('At least three measured quadrupole betas are required');return
        estimate=dict(names=list(sessions),planes={a:dict(beta_m=[s['fit']['beta_m'][i] for s in sessions.values()]) for i,a in enumerate(('x','y'))})
        self.sr_dialog=SRBetaDialog(self.window,estimate);self.sr_dialog.show()
    def edit_selected(self,row,column):
        if self.measurement_busy or self.selected_row() not in self.rows:return
        field={1:'Curr',2:'NX',3:'NY'}.get(column)
        if field:self.edit(self.selected_row(),row,field)
    def select_magnet(self,*_):
        self.refresh()
        self.draw_selected()
        self.update_range_note()

    def update_range_note(self,*_):
        name=self.selected.currentText()
        seed=self.previous_ranges.get(name)
        if not seed or not self.use_history.isChecked():
            self.range_note.setText('Starting range: entered span or XSR preset.')
            self.range_note.setToolTip('')
            return
        low,high=seed['targets_A']
        origin=seed['origin_A']
        stamp=datetime.fromtimestamp(seed['measured_at']).strftime('%Y-%m-%d %H:%M')
        self.range_note.setText(f'Last measured {stamp} · {low:.4g} to {high:.4g} A · '
                                f'Starting offsets: {low-origin:+.4g} to {high-origin:+.4g} A')
        self.range_note.setToolTip(seed['file'])

    def draw_selected(self):
        name=self.selected.currentText()
        result=self.sessions.get(name)
        if name in self.live_rows:
            rows=self.live_rows[name]
            fit=None
            if len(rows)>=3:
                try:fit=fit_qmod([r['k1l'] for r in rows],[r['tunes'] for r in rows])
                except ValueError:pass
            self.draw(dict(name=name,rows=rows,fit=fit),provisional=True)
        elif result:self.draw(result)
        else:self.plot.figure.clear();self.plot.canvas.draw_idle()
    def refresh(self):
        for r,name in self.rows.items():
            self.summary.setItem(r-1,0,QTableWidgetItem(name))
            self.summary.setCellWidget(r-1,1,button('USE' if self.enabled[name] else 'OFF',lambda r=r:self.toggle(r)))
            self.summary.cellWidget(r-1,1).setEnabled(not self.measurement_busy)
            result=self.sessions.get(name)
            for i in range(2):
                text='Skipped' if name in self.skipped else '—'
                item=QTableWidgetItem(text if result is None else f"{result['fit']['beta_m'][i]:.5g}")
                if name in self.skipped:item.setToolTip(self.skipped[name])
                self.summary.setItem(r-1,i+2,item)
        self.refresh_points()

    def refresh_points(self):
        r=self.selected_row()
        if r not in self.rows:return
        self.summary.selectRow(r-1)
        rows=self.live_rows.get(self.rows[r],self.points[self.rows[r]])
        for i in range(5):
            point=rows[i] if i<len(rows) else dict(used=True,current_A=None,tunes=[None,None])
            self.point_table.setCellWidget(i,0,button('USE' if point.get('used',True) else 'OFF',lambda r=r,i=i:self.toggle(r,i)))
            self.point_table.cellWidget(i,0).setEnabled(not self.measurement_busy)
            for col,value in enumerate([point['current_A'],*point['tunes']],1):
                self.point_table.setItem(i,col,QTableWidgetItem('—' if value is None else f'{value:.7g}'))
            self.point_table.setCellWidget(i,4,button('Read',lambda r=r,i=i:self.get_point(r,i)))
            self.point_table.cellWidget(i,4).setEnabled(not self.measurement_busy)
    def toggle(self,r,p=None):
        name=self.rows[r]
        if p is None:
            self.enabled[name]=not self.enabled[name]
        else:
            point=self.points[name][p]
            point['used']=not point['used']
            self.sessions.pop(name,None)
        self.select_magnet()
    def edit(self,r,p,field):
        point=self.points[self.rows[r]][p];old=point['current_A'] if field=='Curr' else point['tunes'][int(field=='NY')]
        value,ok=QInputDialog.getDouble(self,'Edit measured '+field,'Recorded value (does not write magnet)',old or 0.,-10000,10000,8)
        if ok:
            if field=='Curr':point['current_A']=value
            else:point['tunes'][int(field=='NY')]=value
            point.pop('k1l',None);self.sessions.pop(self.rows[r],None);self.select_magnet()
    def point_recovery(self):
        path=Path(self.window.correction_data_directory())/f'qmod_partial_{uuid4().hex}.json'
        def pause(message,partial):
            nonlocal path
            record=dict(schema='dr-qmod-partial-1',status='paused',error=message,**partial)
            path=save_recovery(path,record)
            try:
                self.window.wait_for_measurement_decision(f"{partial['name']}: {message}  |  Saved: {path}")
            except SaveAndEnd:
                record['status']='saved_and_ended'
                save_recovery(path,record)
                raise
        return pause

    def get_point(self,r,p):
        name=self.rows[r];b=self.window.backend
        pause=self.point_recovery()
        rows=list(self.points[name])
        def action(_):
            while True:
                try:
                    current=b.quadrupole_current(name);reading=b.measure_tunes(cancel=self.window.service.cancel)
                    k=b.quadrupole_k1l(name,current)
                    if np.shape(reading['tunes'])!=(2,) or not np.all(np.isfinite([current,k,*reading['tunes']])):
                        raise ValueError('Invalid quadrupole or tune readback')
                    return dict(used=True,current_A=current,k1l=k,tunes=reading['tunes'],measurement=reading)
                except Cancelled:
                    raise
                except (ValueError,RuntimeError,OSError) as exc:
                    if self.window.service.cancel.is_set():raise
                    pause(str(exc),dict(name=name,point_index=p,rows=rows))
        def done(point):
            self.tune_measured.emit(name,point['current_A'],point['tunes'])
            self.points[name][p]=point;self.sessions.pop(name,None);self.refresh()
        self.window.start(action,done)
    def scan(self):
        name=self.selected.currentText()
        if not name:self.window.error('No configured quadrupoles');return
        if self.guarded_scan and name in BATCH_TARGETS:
            self.start_guarded_scan([name],self.span.value());return
        self.start_diagram()
        span=self.span.value();service=QModService(self.window.backend,self.window.service.cancel)
        pause=self.point_recovery()
        seed=self.previous_ranges.get(name) if self.use_history.isChecked() else None
        offsets=np.array(seed['targets_A'])-seed['origin_A'] if seed else [-span/2,span/2]
        def action(progress):
            origin=self.window.backend.quadrupole_current(name)
            return service.scan(name,origin+np.linspace(*offsets,5),progress,on_tune=self.tune_measured.emit,
                                on_points=self.fit_points.emit,on_trouble=pause)
        self.window.start(action,self.received)
    def received(self,result,*,select=True,autosave=True):
        name=result['name'];self.skipped.pop(name,None);self.sessions[name]=result
        self.remember_range(result)
        self.live_rows.pop(name,None)
        self.points[name]=[dict(v,used=v.get('used',True)) for v in result['rows']]
        if autosave:self.save_tune_fit(result)
        if name not in self.rows.values():return
        if select and not self.measurement_busy:self.selected.setCurrentText(name)
        self.refresh()
        if self.selected.currentText()==name:
            self.draw_selected();self.update_range_note()
        if any(v.get('measurement',{}).get('same_shot_verified') is False for v in result['rows']):
            self.note.setText('Readback updates checked; common hardware shot ID unavailable. This qualification is saved with the result.')
    def remember_range(self,record,path=None):
        backend=self.window.backend
        seed=measured_range(record,backend.label,backend.identity,path)
        name=record['name']
        if seed and (name not in self.previous_ranges or seed['measured_at']>self.previous_ranges[name]['measured_at']):
            self.previous_ranges[name]=seed

    def calculate(self):
        if not any(p['current_A'] is not None for points in self.points.values() for p in points):
            self.window.error('Read, scan or load measurement points before fitting beta');return
        for r,name in self.rows.items():
            if not self.enabled[name]:continue
            points=self.points[name]
            if not any(p['current_A'] is not None for p in points):continue
            try:
                chosen=[p for p in points if p.get('used',True) and p['current_A'] is not None]
                kval=[p['k1l'] if 'k1l' in p else self.window.backend.quadrupole_k1l(name,p['current_A']) for p in chosen]
                result=dict(schema='dr-qmod-1',name=name,source=self.window.backend.label,rows=points,
                            fit=fit_qmod(kval,[p['tunes'] for p in chosen]))
                self.sessions[name]=result;self.draw(result);self.save_tune_fit(result)
            except Exception as e:self.window.error(f'{name}: {e}')
        self.refresh()
    def draw(self,result,*,provisional=False):
        self.plot_tune_fit(self.plot.figure,result,provisional)
        self.plot.canvas.draw_idle()

    def save_tune_fit(self,result):
        stem='tune_fit_'+result['name'].replace(':','_')
        save_beta_png(self.window,stem,lambda figure:self.plot_tune_fit(figure,result))

    def plot_tune_fit(self,figure,result,provisional=False):
        figure.clear();axes=figure.subplots(1,2);fit=result['fit']
        rows=[r for r in result['rows'] if r.get('used',True) and r.get('current_A') is not None]
        name=result['name']
        title=f'{name} · {len(rows)}/5 points (in progress)' if provisional else name
        figure.suptitle(title)
        x=np.array([r['k1l'] if 'k1l' in r else self.window.backend.quadrupole_k1l(name,r['current_A']) for r in rows])
        for i,ax in enumerate(axes):
            ax.scatter(x,[r['tunes'][i] for r in rows])
            ax.set(xlabel='K1L [1/m]',ylabel='Tune '+('X' if i==0 else 'Y'))
            if fit is not None:
                ends=np.array([x.min(),x.max()])
                ax.plot(ends,fit['intercept_at_mean'][i]+fit['slope'][i]*(ends-fit['mean_k1l']))
                errors=fit.get('beta_error_m')
                uncertainty=f" ± {errors[i]:.2g}" if errors is not None and errors[i] is not None else ''
                ax.set_title(f"β = {fit['beta_m'][i]:.4g}{uncertainty} m")
    def save(self,path=None):
        sessions={n:self.sessions[n] for n in self.rows.values() if n in self.sessions}
        if not sessions:self.window.error('Calculate or load beta results before saving');return
        if not path:path=QFileDialog.getExistingDirectory(self,'Save Q modulation data / figures',self.window.correction_data_directory())
        if not path:return
        root=Path(path);root.mkdir(parents=True,exist_ok=True)
        (root/f'qmod_{self.family}.json').write_text(json.dumps(serial(list(sessions.values())),indent=2,allow_nan=False)+'\n')
        for name,result in sessions.items():
            self.draw(result);stem='qmod_'+name.replace(':','_')
            for ext in ('png','pdf'):self.plot.save(root/f'{stem}.{ext}')
            rows=result['rows'];np.savetxt(root/f'{stem}.csv',[[r.get('current_A',np.nan),*r['tunes']] for r in rows],delimiter=',',header='current_A,tune_x,tune_y')
        self.window.log('Saved Q modulation: '+str(root))
    def load(self):
        path,_=QFileDialog.getOpenFileName(self,'Open beta results',self.window.correction_data_directory(),'JSON (*.json)')
        if not path:return False
        try:
            self.load_results(Path(path))
            self.history_settings.setValue(self.history_directory_key,str(Path(path).parent))
            return True
        except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
            self.window.error(str(exc))
            return False

    def load_results(self,path):
        batch=read_qmod_results(path)
        for record in batch['sessions']:
            if record['name'] in self.points:self.remember_range(record,path)
        names=[r['name'] for r in batch['sessions']] or batch.get('targets',[])
        if names and not set(names).intersection(self.rows.values()):
            for index,(family,group) in enumerate(self.groups.items()):
                if set(names).intersection(group):
                    self.family_tabs.setCurrentIndex(index)
                    break
        def publish(data,note):
            self.show_batch(data,autosave=False)
            self.xsr_status.setText(' · '.join(filter(None,[path.name,self.xsr_status.text(),note])))
        if batch.get('fit_xsr',True):
            fit_imported_qm(self.window,batch,publish)
        else:
            publish(batch,'')
