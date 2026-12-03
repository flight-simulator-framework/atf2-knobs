"""DRTuning beamtime acquisition, persistent local fit and next-probe display."""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from PyQt6.QtWidgets import (QCheckBox,QComboBox,QFileDialog,QFormLayout,QLabel,QLineEdit,
                             QTableWidgetItem,QVBoxLayout,QWidget)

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
        label('68台スキュー測定パッケージ　｜　SD1R.4 水平bump +0.05 mm')
        label('当日の基準を保存し、固定bump・同じXSR光路と電荷で測定します。開始時に分散分布と代表H/V応答を確認し、同じ光学では往復のたびに全行列を取り直す必要はありません。')
        self.conditions=QLineEdit()
        self.conditions.setPlaceholderText('光学・bumpの閉じ・XSR光路/倍率・電荷・蓄積時間・当日の格子照合')
        self.floor=number(.001,20,.06)
        form=QFormLayout()
        form.addRow('当日の条件',self.conditions)
        form.addRow('往復差の誤差下限 [µm]（反復から設定）',self.floor)
        layout.addLayout(form)
        layout.addLayout(line(button('新規記録',self.new),button('記録を再開',self.reopen)))
        self.location=label('')
        self.status=label('')
        self.currents=table(['スキュー','半幅 ΔI [A]','全幅 ΔI [A]','次の点 ΔI [A]'])
        self.currents.setMaximumHeight(160)
        direction=json.loads(REFERENCE.read_text())['delta_A']
        self.currents.setRowCount(len(direction))
        for i,(coil,d) in enumerate(direction.items()):
            for j,value in enumerate((coil,f'{.5*d:+.4f}',f'{d:+.4f}')):
                self.currents.setItem(i,j,QTableWidgetItem(value))
        layout.addWidget(self.currents)
        label('スキュー操作は運転画面で、常に当日の基準からの差分として実施。XSRはbump固定中のみ。取り直した独立な基準→候補→基準の3点で局所応答を更新します。')
        self.bump=QCheckBox('SD1R.4の閉じた +0.05 mm bump・光路・電荷条件を今回の点で確認')
        self.ok=QCheckBox('入射捕獲・蓄積・取り出し・EXT軌道を照合し当日許容内')
        self.note=QLineEdit()
        self.note.setPlaceholderText('ショットID／時刻・電荷比・EXTジッター・判定根拠')
        for widget in (self.bump,self.ok,self.note):layout.addWidget(widget)
        self.point=button('表示点のXSR 10更新・チューンを取得し更新',self.acquire,True)
        layout.addWidget(self.point)
        self.fit=label('')
        label('全幅で効果が再現したら、履歴内の10.76 pm案に向かう別配分を、1回あたり各台最大0.10 Aずつ追加して検証します。「次の点」は常にセッション開始時からの差分です。')
        label('追加診断　｜　操作前に対象と振幅を確認。RFは±全幅/2、ステアは選んだ1台を最大±指定値で測定し復帰します。各測定で両平面のBPM値・誤差・有効マスクを保存します。')
        self.rf=number(.01,10,1.,2)
        self.amp=number(.01,1,.05,2)
        self.planes={}
        self.diag_buttons=[]
        for axis,names in [('x',owner.backend.hcorrectors),('y',owner.backend.vcorrectors)]:
            combo=QComboBox()
            combo.addItems(list(names))
            self.planes[axis]=combo
        form=QFormLayout()
        form.addRow('RF全幅 [kHz]',self.rf)
        form.addRow('ステア片幅 [A]',self.amp)
        layout.addLayout(form)
        for key,title in [('dispersion','RFを振って分散分布を測定'),('x','水平ステアを振り X/Y 列を測定'),('y','垂直ステアを振り X/Y 列を測定')]:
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
        self.location.setText(f"{self.path}　条件: {run['conditions']}　差の誤差下限 {run['contrast_floor_um']:g} µm" if run else '記録ファイルを選択してください。')
        active=bool(run) and run['backend']==self.owner.backend.identity
        infer=evaluate(run) if run else {}
        scale=infer.get('next_scale')
        self.point.setEnabled(active and scale is not None and self.owner.backend.identity.startswith('epics:'))
        for b in self.diag_buttons:b.setEnabled(active)
        label={0:'開始基準（ΔI = 0）',.5:'半幅',1:'全幅',1.5:'追加1段',2:'追加2段',2.5:'追加3段',None:'保留／検証'}
        offsets=direction(run['reference'],scale) if run and scale is not None else {}
        for i in range(self.currents.rowCount()):
            name=self.currents.item(i,0).text()
            self.currents.setItem(i,3,QTableWidgetItem(f'{offsets[name]:+.4f}' if name in offsets else '—'))
        self.status.setText(f"次の点　{label[scale]}　{infer['decision']}" if run else '')
        if not run:
            self.fit.clear()
            self.diag_info.clear()
            return
        expected=infer['predicted_next_contrast_um']
        contrast=f'{expected:+.3f} µm' if expected is not None else '—'
        self.fit.setText(f"完了 {len(infer['cycles'])} 往復　固定bumpのXSR差の倍率 {infer['gain']:.2f} ± {infer['gain_sd']:.2f}（事後標準偏差）。"
                         f" 当日の確認済み点 {label[infer['best_scale']]}。次の候補−中心 ΔXSR {contrast}。εyは格子予測で、XSRからの絶対測定ではありません。")
        if scale is not None:
            prediction=next(p for p in run['reference']['predictions'] if p['scale']==scale)
            h=prediction['Qx']%1
            v=prediction['Qy']%1
            self.fit.setText(self.fit.text()+f" 表示点の26日固定bump格子：εy {prediction['emit_pm']:.2f} pm、"
                             f"光源 σy {prediction['source_um']:.3f} µm、折返し H {min(h,1-h):.5f} / V {min(v,1-v):.5f}。")
        if run['points']:
            point=run['points'][-1]
            h,v=point['tunes']['tunes']
            self.fit.setText(self.fit.text()+f" 直近の測定：XSR {point['xsr']['mean']:.3f} µm、"
                             f"折返し H {min(h%1,1-h%1):.5f} / V {min(v%1,1-v%1):.5f}。")
        if infer['cycles']:
            last=infer['cycles'][-1]
            self.fit.setText(self.fit.text()+f" 直近の往復：事前予測 {last['before_fit_um']:+.3f}、実測 {last['contrast_um']:+.3f} ± {last['sigma_um']:.3f} µm。")
        notes=[]
        for d in run['diagnostics'][-3:]:
            checks=d.get('comparison') or {}
            summary='、'.join(f"{axis}: RMS差 {v['rms']:.3g} / 標本誤差 {v['sample_noise']:.3g} {d['unit']}" for axis,v in checks.items())
            model=d.get('local_response') or {}
            if any('withheld_setting' in fit for fit in model.values()):
                summary+='　未使用設定の予測残差を記録'
            elif model:
                summary+='　設定間の実測感度を更新'
            notes.append(f"{d['kind']} {d.get('actuator') or ''}　{summary or '参照測定を保存'}")
        self.diag_info.setText('診断記録 '+str(len(run['diagnostics']))+' 件　'+' ／ '.join(notes))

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
            path,_=QFileDialog.getSaveFileName(self,'新規記録',str(default),'JSON (*.json)')
            if not path:return
            raw=json.dumps(dict(run,model=evaluate(run)),ensure_ascii=False,allow_nan=False).encode()
            path=Path(path)
            sync_file(path,None,raw)
            self.run,self.path,self.raw=run,path,raw
            self.reset_confirmation()
            self.refresh()
        except (ValueError,OSError) as e:self.owner.error(str(e))

    def reopen(self):
        name,_=QFileDialog.getOpenFileName(self,'記録を開く',self.owner.correction_data_directory(),'JSON (*.json)')
        if not name:return
        try:
            path=Path(name)
            raw=path.read_bytes()
            run=json.loads(raw)
            if (run['schema']!='dr-shift68-1' or run['reference_sha256']!=hashlib.sha256(REFERENCE.read_bytes()).hexdigest()
                    or run['reference']!=json.loads(REFERENCE.read_text())):
                raise ValueError('参照モデルの版が一致しません。')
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

    def acquire(self):
        if not self.bump.isChecked() or not self.note.text().strip():
            self.owner.error('固定bumpを確認し、ショット・運転指標の照合結果を入力してください。')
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
        self.owner.start(lambda _:capture_point(self.owner.backend,self.owner.service.cancel,run,scale,ok,note),
                         done,label='固定bump XSR・チューン',show_plot=False)

    def probe(self,kind):
        owner=self.owner
        run=self.run
        magnet=self.planes[kind].currentText() if kind in self.planes else None
        amp=self.rf.value() if kind=='dispersion' else self.amp.value()
        panel=owner.panels['orbit']
        if magnet in panel.options.fixed_actuators:
            owner.error('このステアはCOD画面で固定されています。別の対象を選択してください。')
            return
        excluded=tuple(owner.panels['dispersion'].options.excluded_bpms)
        def work(progress):
            live=owner.backend.identity.startswith('epics:')
            state=capture_state if live else lambda b:b.snapshot()
            before=state(owner.backend)
            result=diagnostic(owner.service,kind,magnet,amp,excluded,progress)
            after=state(owner.backend)
            if live:check_state(owner.backend,before,after)
            elif not owner.backend.same_settings(before,after):raise ValueError('診断後の復帰を確認できません。')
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
        owner.start(work,lambda d:self.save({**run,'diagnostics':[*run['diagnostics'],d]}),
                    label='分散分布 RF往復' if magnet is None else magnet+' 応答列の往復',show_plot=False)
