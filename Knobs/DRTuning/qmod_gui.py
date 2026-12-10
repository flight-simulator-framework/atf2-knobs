"""Resizable five-point Q modulation workspace with a selected-magnet table."""
import json
from pathlib import Path
import numpy as np
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QTableWidgetItem,QWidget,QVBoxLayout,QHBoxLayout,QScrollArea,QPushButton,QComboBox,QLabel,QDoubleSpinBox,QInputDialog,QFileDialog
from Knobs.DRCorrection.gui import Plot
from Knobs.DRCorrection.core import serial
from .presentation import button
from .optics import fit_qmod,QModService
from .qmod_xsr import DEFAULT_BETA_RELATIVE_ERROR, MIN_ICT_FRACTION, fit_completed_sessions, run_batch
from .sr_beta import SRBetaView
from .qmod_reference import BATCH_TARGETS, FAMILY_TARGETS, PRESETS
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
        self.batch_scope.addItem('All enabled trims (up to 82)','all')
        form=QGridLayout()
        def field(row,col,title,widget):
            form.addWidget(QLabel(title),row,col);form.addWidget(widget,row,col+1)
        field(0,0,'Batch targets',self.batch_scope)
        self.batch_span=QDoubleSpinBox()
        self.batch_span.setRange(.001,100.);self.batch_span.setDecimals(3);self.batch_span.setValue(4.)
        field(0,2,'Additional trims: full span [A]',self.batch_span)
        self.batch_scope.currentIndexChanged.connect(self.update_batch_span)
        self.tune_clearance=QDoubleSpinBox()
        self.tune_clearance.setDecimals(4);self.tune_clearance.setRange(.0001,.1)
        self.tune_clearance.setSingleStep(.0005);self.tune_clearance.setValue(DEFAULT_TUNE_CLEARANCE)
        self.tune_clearance.setToolTip('Minimum perpendicular distance in fractional tune units from the selected resonance lines.')
        self.resonance_order=QComboBox()
        for order in (2,3,4):self.resonance_order.addItem(f'Orders 1–{order}',order)
        self.resonance_order.setCurrentIndex(self.resonance_order.findData(DEFAULT_RESONANCE_ORDER))
        field(1,0,'Resonance lines',self.resonance_order)
        field(1,2,'Tune clearance',self.tune_clearance)
        self.fit_error=QDoubleSpinBox()
        self.fit_error.setRange(.1,100.);self.fit_error.setSuffix(' %')
        self.fit_error.setValue(100*DEFAULT_BETA_RELATIVE_ERROR)
        field(2,0,'Max β fit error',self.fit_error);v.addLayout(form)
        self.xsr_batch_button=button('Measure enabled trims / fit XSR beta',self.scan_xsr_batch,True)
        self.xsr_batch_button.setEnabled(self.guarded_scan)
        actions=QHBoxLayout();v.addLayout(actions);actions.addWidget(self.xsr_batch_button)
        actions.addWidget(button('Open beta results…',self.load))
        self.xsr_status=QLabel(f'Five points per trim. Minimum ICT: {MIN_ICT_FRACTION:.0%} of its starting value.')
        self.xsr_status.setWordWrap(True);v.addWidget(self.xsr_status)
        box,v=group('1. Magnet and scan range');layout.addWidget(box);self.single_controls=box
        row=QHBoxLayout();v.addLayout(row)
        self.selected=QComboBox();self.selected.setMinimumWidth(130);row.addWidget(QLabel('Magnet'));row.addWidget(self.selected)
        self.span=QDoubleSpinBox();self.span.setRange(.0001,100.);self.span.setDecimals(4);self.span.setSuffix(' A');row.addWidget(QLabel('Full span'));row.addWidget(self.span)
        self.scan_button=button('Scan 5 points / restore',self.scan,True);row.addWidget(self.scan_button);row.addStretch()
        self.note=QLabel('Scan changes the selected magnet current. Editing table values changes recorded data only.');self.note.setWordWrap(True);v.addWidget(self.note)
        split=QSplitter();layout.addWidget(split,1)
        self.summary=QTableWidget(0,4);self.summary.setHorizontalHeaderLabels(['Magnet','Use','βx [m]','βy [m]']);table_style(self.summary);self.summary.verticalHeader().hide()
        listing=QWidget()
        left=QVBoxLayout(listing);left.setContentsMargins(0,0,0,0)
        self.family_tabs=QTabBar();self.family_tabs.setExpanding(False)
        left.addWidget(self.family_tabs);left.addWidget(self.summary)
        split.addWidget(listing)
        detail=QWidget();right=QVBoxLayout(detail);split.addWidget(detail);split.setSizes([320,750]);split.setStretchFactor(1,1)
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
            index=self.family_tabs.addTab({'qm1':'QM trim 1','qm2':'QM trim 2'}.get(family,key))
            self.family_tabs.setTabData(index,family)
            self.family_tabs.setTabEnabled(index,bool(names))
            self.single_spans[family]=4. if family in FAMILY_TARGETS and self.guarded_scan else .02
            for name in names:
                self.enabled[name]=True
                self.points[name]=self.empty_points()
        self.selected.currentIndexChanged.connect(self.select_magnet)
        self.summary.cellClicked.connect(lambda r,c:self.selected.setCurrentIndex(r))
        self.family_tabs.currentChanged.connect(self.change_family)
        first=next((i for i in range(self.family_tabs.count()) if self.family_tabs.isTabEnabled(i)),0)
        self.family_tabs.setCurrentIndex(first)
        if self.family is None:self.change_family(first)

    @staticmethod
    def empty_points():
        return [dict(used=True,current_A=None,tunes=[None,None]) for _ in range(5)]

    def update_batch_span(self,*_):
        self.batch_span.setEnabled(self.family!='qm2' or self.batch_scope.currentData()=='all')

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
        self.batch_scope.setItemText(0,'Five XSR trims (presets)' if self.family=='qm2' else FAMILIES[self.family][0]+' enabled trims')
        self.update_batch_span()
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
        if not busy:self.live_rows.clear()
        self.select_magnet()

    def scan_xsr_batch(self):
        group=BATCH_TARGETS if self.batch_scope.currentData()=='all' else FAMILY_TARGETS.get(self.family,tuple(PRESETS))
        enabled={n for n,use in self.enabled.items() if use}
        self.start_guarded_scan([n for n in group if n in enabled],self.batch_span.value())

    def beta_fit_options(self):
        return dict(tune_clearance=self.tune_clearance.value(),max_relative_error=self.fit_error.value()/100,
                    max_order=self.resonance_order.currentData())

    def start_guarded_scan(self,targets,span,*,use_presets=True):
        if not targets:
            self.window.error('Select at least one enabled beta scan trim.');return
        self.clear_xsr_view()
        self.start_diagram()
        if targets[0] in self.rows.values():self.selected.setCurrentText(targets[0])
        from datetime import datetime
        from Knobs.data_paths import DRTUNING_DIRECTORY
        options=self.beta_fit_options()
        stamp=datetime.now()
        dest=DRTUNING_DIRECTORY/f'{stamp:%Y}'/f'qmod_xsr_{stamp:%Y%m%d_%H%M%S_%f}.json'
        def work(progress):
            progress(0,f'Checking ICT and supplies. Saving to {dest}')
            return run_batch(self.window.backend,self.window.service.cancel,dest,progress,on_tune=self.tune_measured.emit,on_magnet=self.magnet_finished.emit,on_points=self.fit_points.emit,targets=targets,full_span_A=span,use_presets=use_presets,**options)
        def done(data):
            self.show_batch(data,update_magnets=False)
            self.window.log(f'XSR beta measurements saved to {dest}')
        self.window.start(work,done,label=f'Beta scan: {len(targets)} trims',show_plot=False)
    def show_live_points(self,name,rows):
        if name not in self.points:return
        self.live_rows[name]=rows
        if self.selected.currentText()==name:
            self.refresh_points()
            if self.result_tabs.currentWidget() is self.plot:self.draw_selected()

    def show_magnet_result(self,record):
        name=record['name']
        if name not in self.points:return
        self.live_rows.pop(name,None)
        if record.get('status')=='skipped':
            self.sessions.pop(name,None)
            self.skipped[name]=record['reason']
            self.points[name]=self.empty_points()
            if name in self.rows.values():self.select_magnet()
        else:
            self.received(record,select=False)

    def show_batch(self,data,*,update_magnets=True):
        sessions=data['sessions']
        skipped=data.get('skipped',[])
        if update_magnets:
            for record in [*sessions,*skipped]:self.show_magnet_result(record)
        count=len(data.get('targets',PRESETS))
        messages=[f"Measured {len(sessions)}/{count} trims."] if count else []
        if skipped:messages.append('Skipped '+', '.join(r['name'] for r in skipped)+'.')
        if data.get('status')!='complete':messages.append(f"Interrupted. {data.get('error','')}")
        results=data.get('sr_beta')
        note=data.get('sr_beta_note')
        if not results and not note and len(sessions)>=3 and data.get('transport'):
            try:results=fit_completed_sessions(sessions,data['transport'])
            except ValueError as exc:note=f'XSR beta fit unavailable: {exc}'
        if results:
            if self.xsr_view is None:
                self.xsr_view=SRBetaView();self.result_tabs.addTab(self.xsr_view,'XSR beta fit')
            monitor_summary=self.xsr_view.show_fit(results)
            self.result_tabs.setCurrentWidget(self.xsr_view)
            if self.measurement_busy:self.window.tabs.setCurrentWidget(self)
            self.window.latest_sr_beta=serial(results)
            messages.append(monitor_summary+' (estimated from reference optics)')
        else:
            self.clear_xsr_view()
            if note:messages.append(note)
            elif len(sessions)<3:messages.append('XSR fit needs at least three measured trims.')
        self.xsr_status.setText(' '.join(messages))
    def clear_xsr_view(self):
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
    def get_point(self,r,p):
        name=self.rows[r];b=self.window.backend
        def action(_):
            current=b.quadrupole_current(name);reading=b.measure_tunes(cancel=self.window.service.cancel)
            return dict(used=True,current_A=current,k1l=b.quadrupole_k1l(name,current),tunes=reading['tunes'],measurement=reading)
        def done(point):
            self.tune_measured.emit(name,point['current_A'],point['tunes'])
            self.points[name][p]=point;self.sessions.pop(name,None);self.refresh()
        self.window.start(action,done)
    def scan(self):
        name=self.selected.currentText()
        if not name:self.window.error('No configured quadrupoles');return
        if self.guarded_scan and name in BATCH_TARGETS:
            self.start_guarded_scan([name],self.span.value(),use_presets=False);return
        self.start_diagram()
        span=self.span.value();service=QModService(self.window.backend,self.window.service.cancel)
        def action(progress):
            origin=self.window.backend.quadrupole_current(name)
            return service.scan(name,origin+np.linspace(-span/2,span/2,5),progress,on_tune=self.tune_measured.emit,on_points=self.fit_points.emit)
        self.window.start(action,self.received)
    def received(self,result,*,select=True):
        name=result['name'];self.skipped.pop(name,None);self.sessions[name]=result
        self.live_rows.pop(name,None)
        self.points[name]=[dict(v,used=v.get('used',True)) for v in result['rows']]
        if name not in self.rows.values():return
        if select and not self.measurement_busy:self.selected.setCurrentText(name)
        self.refresh()
        if self.selected.currentText()==name:self.draw_selected()
        if any(v.get('measurement',{}).get('same_shot_verified') is False for v in result['rows']):
            self.note.setText('Readback updates checked; common hardware shot ID unavailable. This qualification is saved with the result.')
    def calculate(self):
        if not any(p['current_A'] is not None for points in self.points.values() for p in points):
            self.window.error('Read, scan or load measurement points before fitting beta');return
        for r,name in self.rows.items():
            if not self.enabled[name]:continue
            points=self.points[name]
            if not any(p['current_A'] is not None for p in points):continue
            try:
                chosen=[p for p in points if p['used']]
                kval=[p['k1l'] if 'k1l' in p else self.window.backend.quadrupole_k1l(name,p['current_A']) for p in chosen]
                result=dict(schema='dr-qmod-1',name=name,source=self.window.backend.label,rows=points,
                            fit=fit_qmod(kval,[p['tunes'] for p in chosen]))
                self.sessions[name]=result;self.draw(result)
            except Exception as e:self.window.error(f'{name}: {e}')
        self.refresh()
    def draw(self,result,*,provisional=False):
        self.plot.figure.clear();axes=self.plot.figure.subplots(1,2);fit=result['fit']
        rows=[r for r in result['rows'] if r.get('used',True) and r.get('current_A') is not None]
        name=result['name']
        title=f'{name} · {len(rows)}/5 points (in progress)' if provisional else name
        self.plot.figure.suptitle(title)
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
        self.plot.canvas.draw_idle()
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
            return True
        except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
            self.window.error(str(exc))
            return False

    def load_results(self,path):
        data=json.loads(path.read_text())
        schema=data.get('schema') if isinstance(data,dict) else None
        if schema=='dr-skew-model-diagnostics-1':
            beta=data.get('stages',{}).get('A',{}).get('measurements',{}).get('beta',{})
            if 'data' in beta:data=beta['data']
            elif beta.get('checkpoint'):
                data=json.loads(path.with_name(beta['checkpoint']).read_text())
            else:raise ValueError('This diagnostic file has no beta measurement.')
            schema=data.get('schema')
        if schema=='dr-qmod-xsr-1':
            batch=data
        elif isinstance(data,dict) and data and set(data)<= {'x','y'} and all('monitors' in plane for plane in data.values()):
            batch=dict(status='complete',sessions=[],targets=[],sr_beta=data)
        else:
            records=data if isinstance(data,list) else [data]
            if not records or not all(isinstance(r,dict) and r.get('schema')=='dr-qmod-1' for r in records):
                raise ValueError('Select a Q modulation measurement, XSR beta fit or skew diagnostics file.')
            from .qmod_reference import REFERENCE
            batch=dict(status='complete',sessions=records,targets=[r['name'] for r in records],transport=json.loads(REFERENCE.read_text()))
        names=[r['name'] for r in batch['sessions']]
        if names and not set(names).intersection(self.rows.values()):
            for index,(family,group) in enumerate(self.groups.items()):
                if set(names).intersection(group):
                    self.family_tabs.setCurrentIndex(index)
                    break
        self.show_batch(batch)
        self.xsr_status.setText(f'{path.name}  ·  '+self.xsr_status.text())
