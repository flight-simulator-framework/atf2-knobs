"""Resizable five-point Q modulation workspace with a selected-magnet table."""
import json
from pathlib import Path
import numpy as np
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QWidget,QVBoxLayout,QHBoxLayout,QScrollArea,QPushButton,QComboBox,QLabel,QDoubleSpinBox,QInputDialog,QFileDialog
from Knobs.DRCorrection.gui import Plot
from Knobs.DRCorrection.core import serial
from .optics import fit_qmod,QModService
from .qmod_xsr import DEFAULT_BETA_RELATIVE_ERROR, MIN_ICT_FRACTION, fit_completed_sessions, run_batch
from .qmod_reference import BATCH_TARGETS, FAMILY_TARGETS, PRESETS
from .tune_diagram import TuneDiagram
from .tune_resonance import DEFAULT_RESONANCE_ORDER, DEFAULT_TUNE_CLEARANCE

HERE=Path(__file__).resolve().parent
FAMILIES={'qf1':('QF1R',28),'qf2':('QF2R',26),'qm1':('QMTRIM1',23),'qm2':('QMTRIM2',23)}


class QModPanel(QWidget):
    tune_measured = pyqtSignal(str, float, object)
    magnet_finished = pyqtSignal(object)
    def __init__(self,window,family):
        super().__init__();self.window=window;self.family=family;self.sessions={};self.rows={};self.enabled={};self.points={}
        from types import SimpleNamespace
        from PyQt6.QtCore import Qt
        from PyQt6.QtWidgets import QTableWidget,QSplitter,QFormLayout,QTabWidget
        from .presentation import button,group,table_style
        self.skipped={}
        self.magnet_finished.connect(self.show_magnet_result)
        self.form=SimpleNamespace()
        layout=QVBoxLayout(self)
        box,v=group('Beta scan with ICT and tune checks');layout.addWidget(box)
        self.batch_controls=box
        self.guarded_scan=all(callable(getattr(window.backend,attr,None)) for attr in
                              ('metadata','restore_quadrupole_current','validate_tune_measurement'))
        self.batch_scope=QComboBox()
        self.batch_scope.addItem('Five XSR trims (presets)' if family=='qm2' else FAMILIES[family][0]+' enabled trims','family')
        self.batch_scope.addItem('All enabled trims (up to 82)','all')
        form=QFormLayout();form.addRow('Batch targets',self.batch_scope)
        self.batch_span=QDoubleSpinBox()
        self.batch_span.setRange(.001,100.);self.batch_span.setDecimals(3);self.batch_span.setValue(4.)
        form.addRow('Additional trims: full span [A]',self.batch_span)
        self.batch_scope.currentIndexChanged.connect(lambda _:self.batch_span.setEnabled(family!='qm2' or self.batch_scope.currentData()=='all'))
        self.batch_span.setEnabled(family!='qm2')
        self.tune_clearance=QDoubleSpinBox()
        self.tune_clearance.setDecimals(4);self.tune_clearance.setRange(.0001,.1)
        self.tune_clearance.setSingleStep(.0005);self.tune_clearance.setValue(DEFAULT_TUNE_CLEARANCE)
        self.tune_clearance.setToolTip('Minimum perpendicular distance in fractional tune units from the selected resonance lines.')
        self.resonance_order=QComboBox()
        for order in (2,3,4):self.resonance_order.addItem(f'Orders 1–{order}',order)
        self.resonance_order.setCurrentIndex(self.resonance_order.findData(DEFAULT_RESONANCE_ORDER))
        form.addRow('Resonance lines',self.resonance_order)
        form.addRow('Resonance clearance',self.tune_clearance)
        self.fit_error=QDoubleSpinBox()
        self.fit_error.setRange(.1,100.);self.fit_error.setSuffix(' %')
        self.fit_error.setValue(100*DEFAULT_BETA_RELATIVE_ERROR)
        form.addRow('Max beta relative standard error',self.fit_error);v.addLayout(form)
        self.xsr_batch_button=button('Measure enabled trims / fit XSR beta',self.scan_xsr_batch,True)
        self.xsr_batch_button.setEnabled(self.guarded_scan);v.addWidget(self.xsr_batch_button)
        self.xsr_status=QLabel((' '.join(f'{n} [{lo:g}, {hi:g}] A' for n,(lo,hi) in PRESETS.items())+' | ' if family=='qm2' else '')
                               +f'DR ICT ≥ {MIN_ICT_FRACTION:.0%} of each trim’s starting ICT. Five points per trim, then restore.')
        self.xsr_status.setWordWrap(True);v.addWidget(self.xsr_status)
        box,v=group('1. Magnet and scan range');layout.addWidget(box);self.single_controls=box
        row=QHBoxLayout();v.addLayout(row)
        self.selected=QComboBox();self.selected.setMinimumWidth(130);row.addWidget(QLabel('Magnet'));row.addWidget(self.selected)
        self.span=QDoubleSpinBox();self.span.setRange(.0001,100.);self.span.setDecimals(4);self.span.setValue(4. if family in FAMILY_TARGETS and self.guarded_scan else .02);self.span.setSuffix(' A');row.addWidget(QLabel('Full span'));row.addWidget(self.span)
        self.scan_button=button('Scan 5 points / restore',self.scan,True);row.addWidget(self.scan_button);row.addStretch()
        self.note=QLabel('Scan changes the selected magnet current. Editing table values changes recorded data only.');self.note.setWordWrap(True);v.addWidget(self.note)
        split=QSplitter();layout.addWidget(split,1)
        self.summary=QTableWidget(0,4);self.summary.setHorizontalHeaderLabels(['Magnet','Use','βx [m]','βy [m]']);table_style(self.summary);self.summary.verticalHeader().hide()
        split.addWidget(self.summary)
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
        row.addWidget(button('Open results',self.load))
        row.addWidget(button('SR beta fit from Q modulation',self.sr_beta))
        self.plot=Plot();self.result_tabs.addTab(self.plot,'Tune fits')
        tune_source=getattr(window.backend,'profile',{}).get('qmod_tunes',{})
        self.tune_diagram=TuneDiagram(vertical_readback_is_complement=tune_source.get('mode')=='pvs')
        self.resonance_order.currentIndexChanged.connect(lambda _:self.tune_diagram.set_resonance_order(self.resonance_order.currentData()))
        self.result_tabs.addTab(self.tune_diagram,'Tune diagram')
        self.tune_measured.connect(self.tune_diagram.show_point)
        self.result_tabs.currentChanged.connect(self.prepare_diagram)
        key,count=FAMILIES[family];catalog=getattr(window.backend,'quadrupoles',{})
        names=[n for n,p in catalog.items() if p['family']==key]
        for r,name in enumerate(names,1):
            self.rows[r]=name;self.enabled[r]=True
            self.points[r]=[dict(used=True,current_A=None,tunes=[None,None]) for _ in range(5)]
        self.summary.setRowCount(len(names));self.selected.addItems(names)
        self.selected.currentIndexChanged.connect(self.select_magnet)
        self.summary.cellClicked.connect(lambda r,c:self.selected.setCurrentIndex(r))
        self.scan_button.setEnabled(bool(names))
        if not names:self.note.setText('No quadrupole trims are configured for this interface.')
        self.refresh()
    def prepare_diagram(self,*_):
        if self.result_tabs.currentWidget() is self.tune_diagram and not hasattr(self.tune_diagram,'points'):
            self.tune_diagram.reset()

    def start_diagram(self):
        self.tune_diagram.reset()
        self.result_tabs.setCurrentWidget(self.tune_diagram)

    def set_measurement_busy(self,busy):
        for widget in (self.batch_controls,self.single_controls,self.summary,self.result_tabs.tabBar(),
                       self.result_tabs.widget(0)):
            widget.setEnabled(not busy)

    def scan_xsr_batch(self):
        group=BATCH_TARGETS if self.batch_scope.currentData()=='all' else FAMILY_TARGETS.get(self.family,tuple(PRESETS))
        enabled={n for panel in self.window.qmod.values() for r,n in panel.rows.items() if panel.enabled[r]}
        self.start_guarded_scan([n for n in group if n in enabled],self.batch_span.value())

    def start_guarded_scan(self,targets,span,*,use_presets=True):
        if not targets:
            self.window.error('Select at least one enabled beta scan trim.');return
        self.start_diagram()
        from datetime import datetime
        from Knobs.data_paths import DRTUNING_DIRECTORY
        clearance=self.tune_clearance.value()
        error_limit=self.fit_error.value()/100
        max_order=self.resonance_order.currentData()
        stamp=datetime.now()
        dest=DRTUNING_DIRECTORY/f'{stamp:%Y}'/f'qmod_xsr_{stamp:%Y%m%d_%H%M%S_%f}.json'
        def work(progress):
            progress(0,f'Checking ICT and supplies. Saving to {dest}')
            return run_batch(self.window.backend,self.window.service.cancel,dest,progress,on_tune=self.tune_measured.emit,on_magnet=self.magnet_finished.emit,tune_clearance=clearance,targets=targets,full_span_A=span,use_presets=use_presets,max_relative_error=error_limit,max_order=max_order)
        def done(data):
            self.show_batch(data,update_magnets=False)
            self.window.log(f'XSR beta measurements saved to {dest}')
        self.window.start(work,done,label=f'Beta scan: {len(targets)} trims',show_plot=False)
    def show_magnet_result(self,record):
        name=record['name']
        for panel in self.window.qmod.values():
            if name not in panel.rows.values():continue
            if record.get('status')=='skipped':
                panel.sessions.pop(name,None)
                panel.skipped[name]=record['reason']
                row=next(r for r,n in panel.rows.items() if n==name)
                panel.points[row]=[dict(used=True,current_A=None,tunes=[None,None]) for _ in range(5)]
                panel.select_magnet()
            else:
                panel.received(record)
            break

    def show_batch(self,data,*,update_magnets=True):
        sessions=data['sessions']
        skipped=data.get('skipped',[])
        if update_magnets:
            for record in [*sessions,*skipped]:self.show_magnet_result(record)
        messages=[f"Measured {len(sessions)}/{len(data.get('targets',PRESETS))} trims."]
        if skipped:messages.append('Skipped '+', '.join(r['name'] for r in skipped)+'.')
        if data.get('status')!='complete':messages.append(f"Interrupted. {data.get('error','')}")
        results=data.get('sr_beta')
        note=data.get('sr_beta_note')
        if not results and not note and len(sessions)>=3 and data.get('transport'):
            try:results=fit_completed_sessions(sessions,data['transport'])
            except ValueError as exc:note=f'XSR beta fit unavailable: {exc}'
        if results:
            self.window.latest_sr_beta=serial(results)
            messages.append(' '.join(f"{m['name']} β{axis} = {m['beta_m']:.4g} m"
                            for axis in ('y','x') for m in results[axis]['monitors'])+' (estimated from reference optics)')
        elif note:messages.append(note)
        self.xsr_status.setText(' '.join(messages))
    def selected_row(self):return self.selected.currentIndex()+1
    def sr_beta(self):
        from .sr_beta import SRBetaDialog
        sessions={}
        for panel in self.window.qmod.values():
            for r,n in panel.rows.items():
                if panel.enabled[r] and n in panel.sessions:sessions[n]=panel.sessions[n]
        if len(sessions)<3:self.window.error('At least three measured quadrupole betas are required');return
        estimate=dict(names=list(sessions),planes={a:dict(beta_m=[s['fit']['beta_m'][i] for s in sessions.values()]) for i,a in enumerate(('x','y'))})
        self.sr_dialog=SRBetaDialog(self.window,estimate);self.sr_dialog.show()
    def edit_selected(self,row,column):
        if self.selected_row() not in self.rows:return
        field={1:'Curr',2:'NX',3:'NY'}.get(column)
        if field:self.edit(self.selected_row(),row,field)
    def select_magnet(self,*_):
        self.refresh()
        result=self.sessions.get(self.selected.currentText())
        if result:self.draw(result)
        else:self.plot.figure.clear();self.plot.canvas.draw_idle()
    def refresh(self):
        from PyQt6.QtWidgets import QTableWidgetItem
        from .presentation import button
        for r,name in self.rows.items():
            self.summary.setItem(r-1,0,QTableWidgetItem(name))
            self.summary.setCellWidget(r-1,1,button('USE' if self.enabled[r] else 'OFF',lambda r=r:self.toggle(r)))
            result=self.sessions.get(name)
            for i in range(2):
                text='Skipped' if name in self.skipped else '—'
                item=QTableWidgetItem(text if result is None else f"{result['fit']['beta_m'][i]:.5g}")
                if name in self.skipped:item.setToolTip(self.skipped[name])
                self.summary.setItem(r-1,i+2,item)
        r=self.selected_row()
        if r not in self.rows:return
        self.summary.selectRow(r-1)
        for i,point in enumerate(self.points[r]):
            self.point_table.setCellWidget(i,0,button('USE' if point['used'] else 'OFF',lambda r=r,i=i:self.toggle(r,i)))
            for col,value in enumerate([point['current_A'],*point['tunes']],1):
                self.point_table.setItem(i,col,QTableWidgetItem('—' if value is None else f'{value:.7g}'))
            self.point_table.setCellWidget(i,4,button('Read',lambda r=r,i=i:self.get_point(r,i)))
    def toggle(self,r,p=None):
        if p is None:self.enabled[r]=not self.enabled[r]
        else:self.points[r][p]['used']=not self.points[r][p]['used']
        self.sessions.pop(self.rows[r],None);self.select_magnet()
    def edit(self,r,p,field):
        point=self.points[r][p];old=point['current_A'] if field=='Curr' else point['tunes'][int(field=='NY')]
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
            self.points[r][p]=point;self.sessions.pop(name,None);self.refresh()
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
            return service.scan(name,origin+np.linspace(-span/2,span/2,5),progress,on_tune=self.tune_measured.emit)
        self.window.start(action,self.received)
    def received(self,result):
        name=result['name'];self.skipped.pop(name,None);self.sessions[name]=result
        r=next(r for r,n in self.rows.items() if n==name)
        self.points[r]=[dict(v,used=True) for v in result['rows']];self.selected.setCurrentText(name);self.refresh();self.draw(result)
        if any(v.get('measurement',{}).get('same_shot_verified') is False for v in result['rows']):
            self.note.setText('Readback updates checked; common hardware shot ID unavailable. This qualification is saved with the result.')
    def calculate(self):
        if not any(p['current_A'] is not None for points in self.points.values() for p in points):
            self.window.error('Read, scan or load measurement points before fitting beta');return
        for r,name in self.rows.items():
            if not self.enabled[r] or not name:continue
            points=self.points[r]
            if not any(p['current_A'] is not None for p in points):continue
            try:
                chosen=[p for p in points if p['used']]
                kval=[p['k1l'] if 'k1l' in p else self.window.backend.quadrupole_k1l(name,p['current_A']) for p in chosen]
                result=dict(schema='dr-qmod-1',name=name,source=self.window.backend.label,rows=points,
                            fit=fit_qmod(kval,[p['tunes'] for p in chosen]))
                self.sessions[name]=result;self.draw(result)
            except Exception as e:self.window.error(f'{name}: {e}')
        self.refresh()
    def draw(self,result):
        self.plot.figure.clear();axes=self.plot.figure.subplots(1,2);fit=result['fit']
        rows=[r for r in result['rows'] if r.get('used',True) and r.get('current_A') is not None]
        for i,ax in enumerate(axes):
            # The fit may have been computed from manually supplied current/calibration.
            x=np.array([r['k1l'] if 'k1l' in r else self.window.backend.quadrupole_k1l(result['name'],r['current_A']) for r in rows])
            ax.scatter(x,[r['tunes'][i] for r in rows]);ax.plot(x,fit['intercept_at_mean'][i]+fit['slope'][i]*(x-fit['mean_k1l']))
            errors=fit.get('beta_error_m')
            uncertainty=f" ± {errors[i]:.2g}" if errors is not None and errors[i] is not None else ''
            ax.set(xlabel='K1L [1/m]',ylabel='Tune '+('X' if i==0 else 'Y'),title=f"β = {fit['beta_m'][i]:.4g}{uncertainty} m")
        self.plot.canvas.draw_idle()
    def save(self,path=None):
        if not self.sessions:self.window.error('Calculate or load beta results before saving');return
        if not path:path=QFileDialog.getExistingDirectory(self,'Save Q modulation data / figures',self.window.correction_data_directory())
        if not path:return
        root=Path(path);root.mkdir(parents=True,exist_ok=True)
        (root/f'qmod_{self.family}.json').write_text(json.dumps(serial(list(self.sessions.values())),indent=2,allow_nan=False)+'\n')
        for name,result in self.sessions.items():
            self.draw(result);stem='qmod_'+name.replace(':','_')
            for ext in ('png','pdf'):self.plot.save(root/f'{stem}.{ext}')
            rows=result['rows'];np.savetxt(root/f'{stem}.csv',[[r.get('current_A',np.nan),*r['tunes']] for r in rows],delimiter=',',header='current_A,tune_x,tune_y')
        self.window.log('Saved Q modulation: '+str(root))
    def load(self):
        path,_=QFileDialog.getOpenFileName(self,'Q modulation measurements',self.window.correction_data_directory(),'JSON (*.json)')
        if not path:return
        try:
            values=json.loads(Path(path).read_text())
            if isinstance(values,dict) and values.get('schema')=='dr-qmod-xsr-1':
                self.show_batch(values);return
            for result in values if isinstance(values,list) else [values]:
                if result['name'] in self.rows.values():self.received(result)
        except Exception as e:self.window.error(str(e))
