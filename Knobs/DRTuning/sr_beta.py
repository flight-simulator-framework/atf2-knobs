"""Fit measured absolute beta to public linear transport near SR/SR2.

This is a local constrained Courant-Snyder fit. The external Okugi/Kubo SAD
executables referenced by legacy Turn1024 are not present in op-base.
"""
from datetime import datetime
import json
from pathlib import Path
import numpy as np
from matplotlib.figure import Figure
from scipy.optimize import least_squares
from PyQt6.QtWidgets import QDialog,QVBoxLayout,QHBoxLayout,QPushButton,QLabel,QFileDialog,QScrollArea,QWidget
from Knobs.DRCorrection.gui import Plot
from Knobs.DRCorrection.core import serial
from . import sad_beta


def fit_imported_qm(window, batch, publish):
    """Keep imports without raw measurements readable. Refit QM sessions in SAD."""
    sessions = batch['sessions']
    if len(sessions) < 3:
        publish(batch, '')
        return
    executable = sad_beta.sad_executable()
    if not executable:
        publish(batch, 'SAD unavailable (set DRTUNING_SAD_EXE to sad1.exe).')
        return

    def calculate(progress):
        progress(0, f'Running op-base SAD fit for {len(sessions)} quadrupoles')
        results = sad_beta.run_sad_fit(sessions, executable)
        if window.service.cancel.is_set():
            raise ValueError('SAD import cancelled')
        return dict(batch, sr_beta=results)

    window.start(calculate, lambda data: publish(data, ''), label='QM import · op-base SAD',
                 show_plot=False, monitor_rf=False)


def fit_sr_beta(names,beta,calibration):
    if calibration.get('schema')!='dr-sr-beta-1' or not calibration.get('source'):
        raise ValueError('Supply versioned public SR beta transport')
    available=dict(zip(names,beta));rows=calibration['bpms']
    chosen=[r for r in rows if r['name'] in available and np.isfinite(available[r['name']]) and available[r['name']]>0]
    if len(chosen)<3:raise ValueError('At least three calibrated absolute beta measurements are required')
    y=np.array([available[r['name']] for r in chosen])
    def transport_row(r):
        if 'beta_transport' in r:return r['beta_transport']
        a,b=r['r11'],r['r12_m'];return [a*a,-2*a*b,b*b]
    basis=np.asarray([transport_row(r) for r in chosen],float)
    if basis.shape!=(len(chosen),3) or not np.isfinite(basis).all():raise ValueError('Invalid beta transport basis')
    if np.linalg.matrix_rank(basis)<3:raise ValueError('Degenerate beta transport basis')
    def twiss(p):
        beta0=np.exp(p[0]);alpha=p[1];return np.array([beta0,alpha,(1+alpha*alpha)/beta0])
    result=least_squares(lambda p:(basis@twiss(p)-y)/y,[np.log(np.median(y)),0.],bounds=([-20,-1000],[20,1000]))
    if not result.success:raise ValueError('SR beta fit failed')
    values=twiss(result.x);monitors=[]
    for row in calibration['monitors']:
        a,b=row['r11'],row['r12_m'];monitors.append(dict(name=row['name'],beta_m=float(np.array([a*a,-2*a*b,b*b])@values)))
    return dict(source=calibration['source'],method='local constrained Courant-Snyder fit (not external SAD executable)',
        names=[r['name'] for r in chosen],measured_beta_m=y,fitted_beta_m=basis@values,
        reference_twiss=dict(beta_m=values[0],alpha=values[1],gamma_per_m=values[2]),monitors=monitors,
        relative_residual_rms=float(np.sqrt(np.mean(result.fun**2))))


def save_beta_png(window,stem,draw,*,width=9):
    path=window.beta_plot_directory/f'{stem}_{datetime.now():%Y%m%d_%H%M%S_%f}.png'
    try:
        path.parent.mkdir(parents=True,exist_ok=True)
        figure=Figure(figsize=(width,6),layout='constrained')
        draw(figure)
        figure.savefig(path,dpi=150)
    except Exception as exc:
        message=f'Beta plot export failed: {path} ({exc})'
        window.log(message);window.statusBar().showMessage(message,15000)
    else:
        window.log(f'Saved beta plot: {path}')


def plot_sr_beta(figure,results):
    figure.clear()
    if all(r.get('method')==sad_beta.METHOD and r.get('profile') for r in results.values()):
        ax=figure.subplots()
        summary=[]
        for plane,result in results.items():
            p=result['profile']
            color,style,marker=('black','-','o') if plane=='x' else ('#b32424','--','s')
            ax.plot(p['s_m'],p['beta_m'],color=color,ls=style,label=f'SAD β{plane}')
            ax.plot(p['qm_s_m'],result['measured_beta_m'],ls='none',marker=marker,color=color,
                    markerfacecolor='white',label=f'QM β{plane}',zorder=3)
            sr=next(m['beta_m'] for m in result['monitors'] if m['name']=='SR')
            summary.append(f"β{plane} = {sr:.5f} m    α{plane} = {p['sr_alpha']:.4f}    Bmag{plane} = {p['sr_bmag']:.4f}")
        sr_s=next(iter(results.values()))['profile']['sr_s_m']
        ax.axvline(sr_s,color='#b32424',ls=':',label='SR1')
        ax.set(xlabel='Ring position s [m]',ylabel='β [m]',ylim=(0,None),
               title='SR1   '+'\n        '.join(summary))
        ax.legend(fontsize='small',ncol=2)
        return
    axes=figure.subplots(len(results),1,squeeze=False).ravel()
    for ax,(plane,result) in zip(axes,results.items()):
        names=result['names']
        x=np.arange(len(names))
        ax.plot(x,result['measured_beta_m'],'o',label='Measured')
        ax.plot(x,result['fitted_beta_m'],'x-',label='Fit')
        ax.set_xticks(x,names,rotation=90 if len(names)>10 else 30)
        ax.set_ylabel(f'β{plane} [m]')
        ax.legend(ncol=2,fontsize='small')


class SRBetaView(QWidget):
    """Measured quadrupole betas and fitted monitor betas from one result."""
    def __init__(self):
        super().__init__()
        layout=QVBoxLayout(self)
        self.fit_method=QLabel()
        self.fit_method.setWordWrap(True)
        layout.addWidget(self.fit_method)
        self.primary_beta=QLabel()
        font=self.primary_beta.font()
        font.setBold(True)
        font.setPointSizeF(max(14.,font.pointSizeF()+3))
        self.primary_beta.setFont(font)
        self.primary_beta.hide()
        layout.addWidget(self.primary_beta)
        self.monitors=QLabel()
        self.monitors.setWordWrap(True)
        layout.addWidget(self.monitors)
        scroll=QScrollArea()
        scroll.setWidgetResizable(True)
        self.plot=Plot()
        self.plot.setMinimumHeight(300)
        scroll.setWidget(self.plot)
        layout.addWidget(scroll)

    def show_fit(self,results):
        plane=next(iter(results.values()))
        is_sad=plane.get('method')==sad_beta.METHOD
        description=sad_beta.METHOD if is_sad else plane.get('method','Saved SR beta fit')
        if is_sad:
            description+=f" · {Path(plane['source']).name} ({plane['optics_sha256'][:12]})"
            self.fit_method.setToolTip(plane['source'])
            if plane.get('warnings'):
                description+=' · Initial periodic optics: '+' '.join(plane['warnings'])
        self.fit_method.setText(description)
        self.plot.setMinimumWidth(max(450,26*max(len(r['names']) for r in results.values())))
        plot_sr_beta(self.plot.figure,results)
        primary=''
        comparisons=[]
        for plane,result in results.items():
            for monitor in result['monitors']:
                name=monitor['name']
                is_xsr=name in ('SR','SR1')
                label='XSR (SR1)' if is_xsr else name
                value=f"{label} β{plane} = {monitor['beta_m']:.4g} m"
                if is_xsr and plane=='y':
                    primary=value
                else:
                    comparisons.append(value)
        self.primary_beta.setText(primary)
        self.primary_beta.setVisible(bool(primary))
        self.monitors.setText('    |    '.join(comparisons))
        self.plot.canvas.draw_idle()
        self.displayed_results=results
        return '    |    '.join(filter(None,[primary,*comparisons]))


    def save_temp(self,window,results):
        def draw(figure):
            plot_sr_beta(figure,results)
            figure.suptitle('\n'.join(filter(None,[self.primary_beta.text(),self.monitors.text()])),fontsize=12)
        count=max(len(r['names']) for r in results.values())
        save_beta_png(window,'xsr_beta_fit',draw,width=max(10,.29*count))


class SRBetaDialog(QDialog):
    def __init__(self,window,estimate=None,phase_result=None,*,tbt_panel=None):
        super().__init__(window);self.window=window;self.estimate=estimate;self.phase_result=phase_result;self.calibration=None;self.results={}
        self.tbt_panel=tbt_panel
        self.setWindowTitle('Fit BETA near XSR / SR2');self.resize(850,650)
        layout=QVBoxLayout(self)
        qm_buttons=QHBoxLayout();layout.addLayout(qm_buttons)
        open_qm=QPushButton('Open QM results…');open_qm.clicked.connect(self.open_qm);qm_buttons.addWidget(open_qm)
        use_qm=QPushButton('Use displayed QM fit');qm_buttons.addWidget(use_qm)
        use_qm.clicked.connect(self.use_displayed_qm)
        buttons=QHBoxLayout();layout.addLayout(buttons)
        fit_label='Fit TBT beta' if tbt_panel is not None else 'CALC'
        for text,action in [('Load SR optics',self.load),('Use RFTrack model',self.model_calibration),(fit_label,self.calculate),('SAVE',self.save)]:
            b=QPushButton(text);b.clicked.connect(action);buttons.addWidget(b)
        if hasattr(window,'emittance_panel'):
            b=QPushButton('Estimate XSR emittance');b.clicked.connect(self.emittance);buttons.addWidget(b)
        self.fit_view=None;self.result_label=QLabel();layout.addWidget(self.result_label)
    def open_qm(self):
        from .qmod_xsr import read_qmod_results,batch_sr_beta
        path,_=QFileDialog.getOpenFileName(self,'Open QM beta results',self.window.correction_data_directory(),'JSON (*.json)')
        if not path:return
        try:
            batch=read_qmod_results(Path(path))
            def publish(data,note):
                try:
                    results=batch_sr_beta(data)
                except ValueError as exc:
                    raise ValueError(' '.join(filter(None,[note,str(exc)]))) from exc
                source=f"QM import · {Path(path).name} ({data.get('status','unknown')})"
                self.show_results(results,' '.join(filter(None,[source,note])))
            fit_imported_qm(self.window,batch,publish)
        except (OSError,ValueError,KeyError,TypeError,IndexError,AttributeError) as exc:
            self.window.error(f'Cannot import {Path(path).name}: {exc}')
    def use_displayed_qm(self):
        view=self.window.qmod.xsr_view
        if view is None:
            self.window.error('Open or calculate an XSR beta fit in Q modulation first.')
            return
        panel=self.window.qmod
        if next(iter(view.displayed_results.values())).get('method')==sad_beta.METHOD:
            self.show_results(view.displayed_results,'Q modulation · '+panel.xsr_status.text())
            return
        from .qmod_xsr import batch_sr_beta
        fit_imported_qm(self.window,panel.displayed_batch,
                        lambda data,note:self.show_results(batch_sr_beta(data),' '.join(filter(None,['Q modulation',note]))))
    def show_results(self,results,source):
        view=SRBetaView()
        try:
            view.show_fit(results)
        except Exception:
            view.deleteLater()
            raise
        if self.fit_view is not None:
            self.layout().removeWidget(self.fit_view)
            self.fit_view.deleteLater()
        self.fit_view=view
        self.layout().insertWidget(self.layout().count()-1,view)
        self.results=results
        self.window.latest_sr_beta=serial(results)
        self.result_label.setText(source)
        self.result_label.setWordWrap(True)
    def model_calibration(self):
        def action(progress):
            from .model_optics import sr_beta_calibration
            manager=self.window.service.model_manager
            return sr_beta_calibration(manager.require_current(),manager.optics)
        def done(result):
            self.calibration=result
            self.window.log('RFTrack transport ready for the measured beta fit.')
        self.window.start(action,done)
    def load(self):
        path,_=QFileDialog.getOpenFileName(self,'SR beta transport calibration','','JSON (*.json)')
        if path:
            try:self.calibration=json.loads(Path(path).read_text())
            except Exception as e:self.window.error(str(e))
    def calculate(self):
        try:
            if self.tbt_panel is not None:
                if self.tbt_panel.wave is None:raise ValueError('Read a TBT waveform or open QM results.')
                if self.tbt_panel.estimate is None:self.tbt_panel.analyze()
                if self.tbt_panel.estimate is None:return
                self.estimate=self.tbt_panel.estimate
                self.phase_result=self.tbt_panel.phase_result
            if not self.calibration:raise ValueError('Load independent SR transport calibration')
            results={}
            for axis,cal in self.calibration['planes'].items():
                beta=self.estimate['planes'][axis].get('beta_m');names=self.estimate['names']
                if beta is None and self.phase_result:
                    rows=[r for r in self.phase_result['planes'][axis] if r['valid']]
                    names=[r['names'][0] for r in rows];beta=[r['beta_m'] for r in rows]
                if beta is None:continue
                results[axis]=fit_sr_beta(names,beta,cal)
            if not results:raise ValueError('Absolute beta or phase beta is required')
            self.show_results(results,'Fit from TBT beta' if self.tbt_panel is not None else 'Fit from quadrupole beta')
            self.fit_view.save_temp(self.window,self.results)
        except Exception as e:
            self.window.error(str(e))
    def emittance(self):
        try:
            if not self.results:raise ValueError('Calculate the SR beta fit first')
            panel=self.window.emittance_panel;panel.import_beta(self.results,source=self.result_label.text())
            self.window.tabs.setCurrentWidget(panel);self.hide()
        except Exception as e:self.window.error(str(e))
    def save(self,path=None):
        if not self.results:return
        if not path:path=QFileDialog.getExistingDirectory(self,'Save SR beta fit',self.window.correction_data_directory())
        if not path:return
        root=Path(path);root.mkdir(parents=True,exist_ok=True)
        (root/'sr_beta.json').write_text(json.dumps(serial(self.results),indent=2)+'\n')
        for ext in ('png','pdf'):self.fit_view.plot.save(root/f'sr_beta.{ext}')
