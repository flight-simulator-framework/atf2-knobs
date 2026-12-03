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
        raise ValueError('他の画面がこの記録を保存中です。')
    try:
        if (path.read_bytes() if path.exists() else None) != previous:
            raise ValueError('記録ファイルが別の画面で変更されています。開き直してください。')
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
        v.addLayout(line(button('新規セッション',self.new),button('記録を開く',self.open),
                         button('相談用サマリーをコピー',self.copy_summary)))
        self.file_label = QLabel()
        self.file_label.setWordWrap(True)
        v.addWidget(self.file_label)
        help_text = QLabel('他の設定と電荷条件を揃え、提示されたA・B両点を測定します。磁石は運転画面で操作し、ここには各点のXSR幅を登録します。')
        help_text.setWordWrap(True)
        v.addWidget(help_text)
        self.baseline = button('開始時の電流・校正・上下限を読む',self.snapshot)
        v.addWidget(self.baseline)
        self.origin_label = QLabel()
        self.origin_label.setWordWrap(True)
        v.addWidget(self.origin_label)
        form = QFormLayout()
        v.addLayout(form)
        self.gain = number(-1,1,-.0025,6)
        self.gain.setSingleStep(.0001)
        form.addRow('SF校正 [m⁻¹/A]（初期値はop-base）',self.gain)
        self.center = [number(-100,100,0) for _ in COILS]
        for name,w in zip(COILS,self.center):
            form.addRow(name+' の中心 [開始時からの電流差 A]',w)
        self.step = number(.001,5,.10)
        form.addRow('正負の測定振幅 [A]',self.step)
        self.sigma = number(.001,20,.06)
        form.addRow('XSR 2点の差の不確かさ（ドリフトを含む）[µm]',self.sigma)
        self.policy = QComboBox()
        self.policy.addItems(['モデルを見分ける','XSRを小さくする',*COILS])
        form.addRow('次の測定',self.policy)
        self.proposal = QLabel()
        self.proposal.setWordWrap(True)
        v.addWidget(self.proposal)
        self.target = []
        self.width = []
        self.read_buttons = []
        for j in range(2):
            label = QLabel()
            w = number(0,1000,0,4)
            w.setSpecialValueText('未入力')
            action = button('XSR 10点を読む',lambda j=j:self.capture(j))
            self.target.append(label)
            self.width.append(w)
            self.read_buttons.append(action)
            v.addLayout(line(label,w,action))
            w.valueChanged.connect(lambda _,j=j:self.samples.__setitem__(j,None))
        self.note = QLineEdit()
        self.note.setPlaceholderText('例：バンチ電荷、基準復帰時のXSR、光学条件')
        v.addWidget(self.note)
        self.charge = QCheckBox('XSR読取時にLinac末端・BT末端・DRの電荷とIOC時刻も記録')
        self.charge.setEnabled(self.live)
        v.addWidget(self.charge)
        self.holdout = QCheckBox('検証専用ペア（測定前に選択。予測誤差だけを記録）')
        v.addWidget(self.holdout)
        v.addLayout(line(button('この独立な測定ペアで更新・保存',self.add,True),
                         button('直前のペアを取り消す',self.undo)))
        self.feedback = QLabel()
        self.feedback.setWordWrap(True)
        v.addWidget(self.feedback)
        self.stats = QLabel()
        self.stats.setWordWrap(True)
        v.addWidget(self.stats)
        self.tables = QTabWidget()
        self.ranking = table(['候補ID','従来の順位群','現在の重み [%]'])
        self.history = table(['測定','用途','コイル','実測 ΔXSR [µm]','測定前予測 [µm]','残差 [µm]'])
        self.tables.addTab(self.ranking,'候補モデル')
        self.tables.addTab(self.history,'予測と実測')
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
        self.file_label.setText(str(self.path) if self.path else '新規記録：最初の測定ペアを登録するときに保存先を選びます。')
        fixed = bool(self.record['observations'])
        origin = self.record['origin_A']
        self.baseline.setEnabled(self.live and not fixed and self.record['backend']==self.owner.backend.identity)
        self.gain.setEnabled(not fixed and origin is None)
        origin_text = ('開始電流は手動の基準点。提案は電流差です。' if origin is None else
                       f'開始電流 SF1R.1 {origin[0]:.3f} A / SF1R.32 {origin[1]:.3f} A。')
        self.origin_label.setText(f'{origin_text} 応答は {self.ensemble.reference} の光学からの予測です。')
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
            self.proposal.setText(str(exc) or 'この条件で比較可能な測定点がありません。')
        for j,b in enumerate(self.read_buttons):
            b.setEnabled(bool(self.active) and self.live and origin is not None
                         and self.record['backend']==self.owner.backend.identity)
            if not self.active:
                self.target[j].setText('—')
        if self.active:
            r = self.active
            self.proposal.setText(f"測定候補 {r['coil']}。予測 ΔXSR（B−A）{r['mean_um']:+.3f} µm、候補間の標準偏差 {r['spread_um']:.3f} µm。"
                                  f" 従来の上位10 / 残り57の中央値 {r['top_median_um']:+.3f} / {r['others_median_um']:+.3f} µm。"
                                  f" 現在の中心より細くなる予測の重み {100*r['probability_narrower']:.0f}%"
                                  f"（{'AB'[r['best']]}点、平均変化 {r['expected_xsr_change_um']:+.3f} µm）。")
            for j,pt in enumerate(r['points']):
                axis = COILS.index(r['coil'])
                loc = f'ΔI {pt[axis]:+.3f} A'
                if origin is not None:
                    loc += f'（{origin[axis]+pt[axis]:.3f} A）'
                self.target[j].setText(f"{'AB'[j]}点 {r['coil']} {loc}　XSR [µm]")
        if weights is None:
            return
        held = [c for o,c in zip(self.record['observations'],checks) if o.get('holdout')]
        validation = ''
        if held:
            mae = np.mean([abs(c['residual_um']) for c in held])
            equal = np.mean([abs(c['measured_um']-c['equal_weight_prediction_um']) for c in held])
            validation = f'　検証{len(held)}組の平均絶対誤差 {mae:.3f} µm（全67等重み {equal:.3f} µm）'
        self.stats.setText(f"測定 {len(checks)} 組　有効候補数 {1/(weights@weights):.1f} / 67　従来の上位10にある重み {100*weights[self.ensemble.top].sum():.1f}%"
                           + validation
                           + ('　直前の実測が全候補の予測から不確かさの3倍以上離れています。光学・電荷・ドリフトを確認。'
                              if checks and checks[-1]['outside'] else ''))
        order = np.argsort(-weights,kind='stable')
        self.ranking.setRowCount(len(order))
        for row,k in enumerate(order):
            self.set_row(self.ranking,row,[self.ensemble.ids[k],'上位10' if self.ensemble.top[k] else '残り57',f'{100*weights[k]:.3f}'])
        self.history.setRowCount(len(checks))
        for i,(obs,c) in enumerate(zip(self.record['observations'],checks)):
            self.set_row(self.history,i,[i+1,'検証' if obs.get('holdout') else '更新',obs['coil'],f"{c['measured_um']:+.4f}",f"{c['prior_prediction_um']:+.4f}",f"{c['residual_um']:+.4f}"])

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
        name,_=QFileDialog.getOpenFileName(self,'ビームタイム記録を開く',self.owner.correction_data_directory(),'JSON (*.json)')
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
                raise ValueError('電流読戻しまたは校正が測定点と一致しません。')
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
            self.message(f"{'AB'[j]}点で新しいXSR更新10点を読みました。")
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
            name,_=QFileDialog.getSaveFileName(self,'ビームタイム記録の保存先',str(default),'JSON (*.json)')
            if not name:
                return
            path=Path(name)
        data=json.dumps(record,ensure_ascii=False,allow_nan=False,indent=2).encode()
        sync_file(path,self.previous,data)
        self.record,self.path,self.previous=record,path,data
        self.clear_pair()
        self.refresh()
        self.message('測定記録と候補の重みを保存しました。')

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
        text.append('現在の重み上位：'+'、'.join(
            f"{self.ranking.item(j,0).text()} ({self.ranking.item(j,2).text()}%)"
            for j in range(min(5,self.ranking.rowCount()))))
        for obs,c in zip(self.record['observations'],self.record.get('prediction_checks',[])):
            a,b=obs['points']
            text.append(f"{obs['time']} {obs['coil']} {'検証' if obs.get('holdout') else '更新'} "
                        f"ΔI A点 {a['offset_A']} / B点 {b['offset_A']} A　ΔXSR実測 {c['measured_um']:+.3f} µm "
                        f"（差の不確かさ {obs['contrast_uncertainty_um']:.3f} µm）、測定前予測 {c['prior_prediction_um']:+.3f} µm　{obs['note']}")
        QApplication.clipboard().setText('\n'.join(text))
        self.message('相談用の記録をコピーしました。')
