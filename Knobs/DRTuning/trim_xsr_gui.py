"""SD/SF trim current scans with live and verified XSR results."""
from copy import deepcopy
from datetime import datetime

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,QDoubleSpinBox,
                             QTableWidget,QTableWidgetItem,QAbstractItemView,QHeaderView,QSplitter)
from Knobs.data_paths import DRTUNING_DIRECTORY, OP_TEMPFILES_DIRECTORY
from Knobs.DRCorrection.gui import Plot
from .skew_coil_scan import DEFAULT_COILS
from .skew_targets import COILS
from .trim_xsr_scan import run_trim_scan


class TrimXSRPanel(QWidget):
    observation=pyqtSignal(object,object)

    def __init__(self,owner):
        super().__init__()
        self.owner=owner
        self.rows={}
        self.stamp=None
        layout=QVBoxLayout(self)
        controls=QHBoxLayout()
        layout.addLayout(controls)
        controls.addWidget(QLabel('Initial step'))
        self.step=QDoubleSpinBox()
        self.step.setRange(.001,5.)
        self.step.setDecimals(3)
        self.step.setSingleStep(.05)
        self.step.setValue(.2)
        self.step.setSuffix(' A')
        controls.addWidget(self.step)
        for label,names in [('Default 4',DEFAULT_COILS),('All',COILS),('Clear',())]:
            button=QPushButton(label)
            button.clicked.connect(lambda _,names=names:self.select(names))
            controls.addWidget(button)
        controls.addStretch()
        self.start_button=QPushButton('Scan selected')
        self.start_button.setProperty('primary',True)
        self.start_button.clicked.connect(self.start)
        controls.addWidget(self.start_button)
        splitter=QSplitter()
        layout.addWidget(splitter)
        self.coils=(*DEFAULT_COILS,*(n for n in COILS if n not in DEFAULT_COILS))
        self.grid=QTableWidget(len(self.coils),3)
        self.grid.setHorizontalHeaderLabels(['Trim','Status','Final [A]'])
        self.grid.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.grid.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.grid.verticalHeader().hide()
        self.grid.setAlternatingRowColors(True)
        for i,coil in enumerate(self.coils):
            item=QTableWidgetItem(coil)
            item.setFlags(item.flags()|Qt.ItemFlag.ItemIsUserCheckable)
            self.grid.setItem(i,0,item)
        splitter.addWidget(self.grid)
        self.plot=Plot()
        splitter.addWidget(self.plot)
        splitter.setStretchFactor(1,1)
        self.status=QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.grid.cellClicked.connect(self.show_coil)
        self.select(DEFAULT_COILS)
        self.grid.itemChanged.connect(self.refresh)
        self.observation.connect(self.display)
        self.last_file=None

    def selected(self):
        return [n for i,n in enumerate(self.coils) if self.grid.item(i,0).checkState()==Qt.CheckState.Checked]

    def select(self,names):
        self.grid.blockSignals(True)
        for i,n in enumerate(self.coils):
            self.grid.item(i,0).setCheckState(Qt.CheckState.Checked if n in names else Qt.CheckState.Unchecked)
        self.grid.blockSignals(False)
        self.refresh()

    def refresh(self,*_):
        count=len(self.selected())
        self.start_button.setText(f'Scan selected ({count})')
        self.start_button.setEnabled(bool(count and self.owner.skew_targets.current_control_available and
                                          callable(getattr(self.owner.backend,'sample_xsr',None))))

    def show_coil(self,i,_column):
        row=self.rows.get(self.coils[i])
        if row:
            self.draw(row,None)
            self.status.setText(row.get('reason') or row['status'])

    def draw(self,row,live):
        self.plot.figure.clear()
        ax=self.plot.figure.subplots()
        points=row['points']
        if points:
            ax.errorbar([p['command_A'] for p in points],[p['xsr']['mean'] for p in points],
                        yerr=[p['xsr']['sem'] for p in points],fmt='o',label='10-update mean ± SEM')
        if live:
            current,sample=live
            values=sample.get('values',[sample['mean']])
            ax.scatter(np.full(len(values),current),values,color='C0',alpha=.35,label='Current samples')
        if row.get('fit'):
            fit=row['fit']
            ax.plot(row['baseline_A']+np.asarray(fit['amplitude_A']),fit['size_um'],color='C1',label='Fit')
        if 'final_A' in row:
            ax.axvline(row['final_A'],color='C2',ls=':',label='Final setting')
        ax.set(title=row['coil']+' · XSR',xlabel='Trim current [A]',ylabel='Vertical XSR σ [µm]')
        if points or live:ax.legend(fontsize=8)
        ax.grid(alpha=.2)
        self.plot.canvas.draw_idle()

    def display(self,row,live):
        n=row['coil'];i=self.coils.index(n)
        self.rows[n]=row
        self.grid.setItem(i,1,QTableWidgetItem(row['status']))
        self.grid.scrollToItem(self.grid.item(i,0))
        self.status.setText(n+' · '+str(row.get('reason') or row['status']))
        self.draw(row,live)
        if 'final_A' in row:
            self.grid.setItem(i,2,QTableWidgetItem(f"{row['final_A']:.3f}"))
            if row['points']:
                try:
                    OP_TEMPFILES_DIRECTORY.mkdir(parents=True,exist_ok=True)
                    self.plot.save(OP_TEMPFILES_DIRECTORY/f'trim_xsr_{n}_{self.stamp}.png')
                except OSError as exc:
                    self.owner.log(f'{n}: plot save failed: {exc}')

    def start(self):
        selected=self.selected()
        if not selected:return
        stamp=datetime.now()
        self.stamp=stamp.strftime('%Y%m%d_%H%M%S_%f')
        path=DRTUNING_DIRECTORY/f'{stamp:%Y}'/f'trim_xsr_{self.stamp}.json'
        self.last_file=path
        step=self.step.value()
        owner=self.owner
        fixed=set(owner.panels['skew'].options.fixed_actuators)|set(owner.panels['orbit'].options.fixed_actuators)
        self.rows.clear()
        self.plot.figure.clear()
        self.plot.canvas.draw_idle()
        for i,n in enumerate(self.coils):
            self.grid.setItem(i,1,QTableWidgetItem('Queued' if n in selected else ''))
            self.grid.takeItem(i,2)

        def work(progress):
            return run_trim_scan(owner.backend,owner.service,owner.skew_targets.path,path,selected,step,fixed,
                                 progress,lambda row,live:self.observation.emit(deepcopy(row),deepcopy(live)),
                                 owner.wait_for_measurement_decision)

        def done(record):
            kept=sum(row['status']=='Optimum set' for row in record['coils'].values())
            self.status.setText(f'{kept} changed / {len(selected)} trims · {path}')
            owner.log(self.status.text())

        owner.start(work,done,label='SD/SF TRIM scan',pausable=True,show_plot=False,manual_checkpoint=path)
