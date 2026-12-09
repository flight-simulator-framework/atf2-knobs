"""Operator panel for the 68 absolute skew trim current targets."""
from hashlib import sha256
from datetime import datetime
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QStandardPaths, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QComboBox, QFormLayout, QLabel, QProgressBar, QTableWidgetItem, QVBoxLayout, QWidget

from Knobs.data_paths import DRTUNING_DIRECTORY
from .beamtime_agent_gui import line, table
from .presentation import button
from .qm_checkpoint import save_checkpoint
from .skew_targets import COILS, TRIAL, next_step, operate, predicted_xsr, target, trial_model, vector
from .skew_diagnostics import ITEMS, LABELS, RETURN_ITEMS, STAGES, measure_package, steerers, tune_snapshot


class SkewTargetsPanel(QWidget):
    diagnostic_update=pyqtSignal(str,str,str)
    exclusion_log=pyqtSignal(str)
    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.exclusion_log.connect(owner.log)
        backend=owner.backend
        coils={n.removeprefix('dr:').removesuffix('$SKEW') for n in backend.skews}
        mapping=getattr(backend,'mapping',{})
        self.current_control_available=(backend.unit('skews')=='A' and coils==set(COILS)
                                        and all({'read','set'}<=mapping.get(n,{}).keys() for n in backend.skews))
        self.current = self.readings = self.origin = None
        self.trial_anchor = None
        key = sha256(owner.backend.identity.encode()).hexdigest()[:16]
        root = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation)
        self.path = Path(root) / 'ATF' / 'DRTuning' / f'skew68-start-{key}.json'
        layout = QVBoxLayout(self)
        self.optics = QComboBox()
        self.optics.addItem('11月26日 SD1R.4 +0.05 mm 固定bump', '26-fixed-bump')
        self.optics.addItem('11月26日 夕方', '26-evening')
        self.optics.addItem('12月9日 アラインメント変更後・XSR実測', TRIAL)
        self.choice = QComboBox()
        self.legacy_choices = [
                ('3 BPM保護・小変更案の半幅', 'half'),
                ('3 BPM保護・小変更案', 'protected-small_target_A'),
                ('3 BPM保護・全電流最適化案', 'protected-full_target_A'),
                ('前回案・COD制約なし', 'unprotected_target_A')]
        form = QFormLayout()
        form.addRow('参照光学', self.optics)
        form.addRow('目標電流', self.choice)
        layout.addLayout(form)
        self.description = QLabel()
        self.description.setWordWrap(True)
        layout.addWidget(self.description)
        self.grid = table(['電源', '開始設定 [A]', '現在設定 [A]', '実電流 [A]', '次の1段 [A]', '目標 [A]'])
        layout.addWidget(self.grid, 1)
        self.grid.setRowCount(len(COILS))
        self.note = QLabel()
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        buttons = [('現在値を読む', 'read'), ('一気にアプライ', 'apply'),
                   ('0.5 Aずつアプライ', 'step'), ('最初に戻す', 'restore')]
        self.actions = {mode: button(title, lambda mode=mode: self.perform(mode))
                        for title, mode in buttons}
        layout.addLayout(line(*self.actions.values()))
        self.diagnostics=QWidget()
        dl=QVBoxLayout(self.diagnostics)
        self.diagnose_button=button('モデル診断を一括測定（A → B → A）',self.diagnose)
        dl.addWidget(self.diagnose_button)
        self.diagnostic_table=table(['測定項目','開始 A','比較 B','復帰 A'])
        self.diagnostic_table.setRowCount(len(ITEMS))
        dl.addWidget(self.diagnostic_table)
        self.diagnostic_progress=QProgressBar()
        self.diagnostic_progress.setRange(0,len(ITEMS)*2+len(RETURN_ITEMS))
        self.diagnostic_progress.setFormat('%v / %m 項目')
        dl.addWidget(self.diagnostic_progress)
        layout.addWidget(self.diagnostics,1)
        self.diagnostic_update.connect(self.update_diagnostic)
        if self.current_control_available:self.optics.setCurrentIndex(self.optics.findData(TRIAL))
        self.optics.currentIndexChanged.connect(self.change_optics)
        self.choice.currentIndexChanged.connect(self.show_values)
        self.change_optics()

    def change_optics(self,*_):
        trial = self.optics.currentData()==TRIAL
        self.choice.blockSignals(True)
        self.choice.clear()
        for label,key in ([('半幅 → 改善したら全幅','auto'),('半幅のみ','half'),('全幅のみ','full')] if trial else self.legacy_choices):
            self.choice.addItem(label,key)
        self.choice.blockSignals(False)
        self.current=self.readings=self.trial_anchor=self.trial_plan=None
        self.actions['step'].setVisible(not trial)
        self.actions['apply'].setText('XSRで候補を試す' if trial else '一気にアプライ')
        self.diagnostics.setVisible(trial)
        if trial:self.reset_diagnostics(self.diagnostic_steerers())
        self.description.setText(
            '12月9日格子の68台電流差を開始設定に加えます。開始・候補・復帰でXSRを各10更新測定し、候補が開始・復帰の平均を少しでも下回れば採用します。'
            if trial else '目標は11月26日の計算による絶対設定 [A]。0.5 Aずつでは残りの電流差を同じ比率で縮めます。取り出し3局の20 µmは参照格子での予測です。')
        self.show_values()

    def trial_delta(self):
        return vector((self.trial_plan or trial_model())['delta_A'])*self.trial_fraction()

    def trial_fraction(self):
        if self.choice.currentData()=='auto':
            if self.current is None or self.trial_anchor is None:return .5
            if np.allclose(self.current,self.trial_anchor,rtol=0,atol=.001):return .5
            return 1.
        return .5 if self.choice.currentData()=='half' else 1.

    def goal(self):
        if self.optics.currentData()==TRIAL:
            base=self.trial_anchor if self.trial_anchor is not None else vector(trial_model()['baseline_A'])
            values = base+self.trial_delta()
            if self.current is not None and self.trial_plan:
                held = np.isin(COILS,self.trial_plan.get('excluded_coils', []))
                values[held] = self.current[held]
            return values
        return target(self.optics.currentData(), self.choice.currentData())

    def show_values(self):
        goal = self.goal()
        trial=self.optics.currentData()==TRIAL
        step = ((goal-self.trial_anchor if self.trial_anchor is not None else self.trial_delta()) if trial else
                next_step(self.current, goal) if self.current is not None else None)
        self.grid.horizontalHeaderItem(4).setText('開始からの差 [A]' if trial else '次の1段 [A]')
        self.grid.horizontalHeaderItem(1).setText('試験基準 [A]' if trial else '開始設定 [A]')
        for i, name in enumerate(COILS):
            self.grid.setItem(i, 0, QTableWidgetItem(name))
            for j, values in enumerate((self.trial_anchor if trial else self.origin, self.current, self.readings, step, goal), 1):
                self.grid.setItem(i, j, QTableWidgetItem('—' if values is None else f'{values[i]:+.4f}'))
        mismatch_count = 0
        if self.current is not None and self.readings is not None and self.current_control_available:
            tolerance = float(self.owner.backend.profile['current_tolerance_A'])
            diff = self.readings - self.current
            for row in np.flatnonzero(abs(diff) > tolerance):
                mismatch_count += 1
                item = self.grid.item(int(row), 3)
                item.setBackground(QColor('#ffe0ae'))
                item.setForeground(QColor('#332100'))
                item.setToolTip(f'{COILS[row]}　読戻し − 設定 = {diff[row]:+.5f} A（許容差 ±{tolerance:g} A）')
        available = self.current_control_available
        for action in self.actions.values():
            action.setEnabled(available)
        if trial:self.actions['apply'].setEnabled(available and self.trial_anchor is not None)
        self.diagnose_button.setEnabled(available)
        self.actions['restore'].setEnabled(available and self.path.exists())
        if not available:
            message = 'このインターフェースは電源電流 [A] の設定に対応していません。'
        elif trial and self.trial_anchor is None:
            message='表示は12月9日の基準電流に対する案です。「現在値を読む」で今回の目標を確認してください。'
        elif self.current is None:
            message = '「現在値を読む」で差分を確認できます。初回の変更直前に全台の開始設定を保存します。'
        else:
            distance = np.max(abs(goal-self.current))
            message = f'表示中の設定から目標まで最大 {distance:.4f} A。'
        if trial:
            proposal=trial_model()
            fraction=self.trial_fraction()
            if self.trial_plan:
                cal=self.trial_plan['calibration_per_m_per_A']
                scale=self.trial_plan['field_scale']
                message+=f"　実機校正 SD {cal['SD']:+.6g} / SF {cal['SF']:+.6g} m⁻¹/A、全幅はモデル磁場差の {scale:.1%}。"
                fraction*=scale
            held=(self.trial_plan or {}).get('excluded_coils', [])
            if held:message+='　試験対象外 '+', '.join(held)+'。'
            predicted=predicted_xsr(proposal,fraction)
            if not held:message+=(f"　12月9日の格子予測 {proposal['replay'][0]['xsr_um']:.2f} → "
                      f"{predicted:.2f} µm。採否は今回測定するXSRで決まります。")
        if mismatch_count:
            message += f'　読戻し差が ±{tolerance:g} A を超える電源は {mismatch_count} 台です（橙色の警告。設定が指令値なら続行）。'
        if self.path.exists():
            message += f'　復帰用の開始電流: {self.path}'
        self.note.setText(message)

    def log_warning(self,event):
        rows=event['warnings']
        details='、'.join(f"{r['coil']} {r['difference_A']:+.4f} A" for r in rows)
        self.exclusion_log.emit(f"実電流の読戻し差（警告） {details}。記録先 {self.path.with_suffix('.readback-warnings.jsonl')}")

    def log_exclusions(self,event):
        rows=event['excluded']
        details='、'.join(f"{r['coil']}（期待設定 {r['expected_set_A']:+.4f}、確認設定 {r['set_A']:+.4f} A）" for r in rows)
        self.exclusion_log.emit(f"スキュー操作から {len(rows)} 台を除外　{details}。記録先 {self.path.with_suffix('.exclusions.jsonl')}")

    def diagnostic_steerers(self):
        return steerers(self.owner.backend,self.owner.panels['orbit'].options.fixed_actuators)

    def reset_diagnostics(self,magnets):
        self.diagnostic_progress.setValue(0)
        for row,key in enumerate(ITEMS):
            title=LABELS[key]
            if key in magnets:title+=f"（{magnets[key] or '対象なし'} ±0.05 A）"
            for col,value in enumerate([title,'待機','待機','待機' if key in RETURN_ITEMS else '—']):
                self.diagnostic_table.setItem(row,col,QTableWidgetItem(value))
        self.diagnostic_table.resizeColumnsToContents()

    def update_diagnostic(self,stage,key,message):
        item=self.diagnostic_table.item(ITEMS.index(key),STAGES.index(stage)+1)
        item.setText(message)
        self.diagnostic_table.scrollToItem(item)
        if message in ('完了','一部欠測','欠測'):
            self.diagnostic_progress.setValue(self.diagnostic_progress.value()+1)

    def diagnose(self):
        backend=self.owner.backend
        magnets=self.diagnostic_steerers()
        excluded=tuple(self.owner.panels['dispersion'].options.excluded_bpms)
        self.reset_diagnostics(magnets)
        stamp=datetime.now()
        dest=DRTUNING_DIRECTORY/f'{stamp:%Y}'/f'skew_model_diagnostics_{stamp:%Y%m%d_%H%M%S_%f}.json'
        self.note.setText(f'診断を開始します。各測定の保存先 {dest}')
        steps=self.diagnostic_progress.maximum()
        def work(progress):
            cancel=self.owner.service.cancel
            def update(stage,key,message):
                self.diagnostic_update.emit(stage,key,message)
                if message=='測定中':
                    index=STAGES.index(stage)*len(ITEMS)+ITEMS.index(key)
                    progress(int(100*index/steps),f'{stage}　{LABELS[key]}')
            try:
                read=operate(backend,self.path,'read_trial',None,cancel.is_set)
                displayed_plan=read[4].copy()
                def log_excluded(event):
                    displayed_plan['excluded_coils']=[r['coil'] for r in event['excluded']]
                    self.log_exclusions(event)
                package=measure_package(backend,self.path,read[3],cancel,excluded,magnets,dest,update,plan=read[4],on_exclude=log_excluded,on_warning=self.log_warning)
                return (package,displayed_plan),None
            except Exception as exc:
                return None,str(exc)
        def done(value):
            package,error=value
            if error:
                self.current=self.readings=self.trial_anchor=self.trial_plan=None
                self.show_values()
                self.note.setText('診断中断。'+error+(f'　途中結果 {dest}' if dest.exists() else ''))
                self.owner.error(error)
                return
            (result,status),self.trial_plan=package
            self.current,self.readings,self.origin,self.trial_anchor=result[:4]
            self.show_values()
            message=('診断完了（一部欠測）。' if status=='complete_with_missing' else '診断完了。')+f'開始電流に復帰。保存先 {dest}'
            self.note.setText(message);self.owner.log(message)
        self.owner.log('モデル診断の保存先 '+str(dest))
        self.owner.start(work,done,label='スキューモデル一括診断',show_plot=False)

    def perform(self, mode):
        trial=self.optics.currentData()==TRIAL
        goal = self.goal()
        if trial and mode=='apply':
            mode='sequence' if self.choice.currentData()=='auto' else 'trial'
            goal=vector(self.trial_plan['delta_A']) if mode=='sequence' else self.trial_delta()
        if trial and mode=='read':mode='read_trial'
        groups=6 if mode=='sequence' and self.trial_fraction()==.5 else 3
        preview=self.trial_anchor
        plan=self.trial_plan
        stamp=datetime.now()
        destination=DRTUNING_DIRECTORY/f'{stamp:%Y}'/f'skew_xsr_trial_{stamp:%Y%m%d_%H%M%S_%f}.json'
        self.current = self.readings = self.origin = None
        self.show_values()
        exclusions=[]
        def work(progress):
            def excluded(event):
                exclusions.append(event)
                self.log_exclusions(event)
            records=[]
            levels=[]
            result=error=None
            try:
                def sample(stage):
                    data=self.owner.backend.sample_xsr(
                        self.owner.service.cancel,count=10,
                        callback=lambda r:progress(int(100*(10*len(records)+r['count'])/(10*groups)),f"{stage}　XSR {r['count']}/10"))
                    records.append(dict(stage=stage,xsr=data,tbt_pv_snapshot=tune_snapshot(self.owner.backend,data)))
                    return data
                def level_done(fraction,accepted,settings,readings,message):
                    levels.append(dict(fraction=fraction,accepted=accepted,settings_A=settings,
                                       readbacks_A=readings,message=message))
                result = operate(self.owner.backend, self.path, mode, goal,self.owner.service.cancel.is_set,
                                 sample=sample,preview_anchor=preview,level_done=level_done,preview_plan=plan,on_exclude=excluded,on_warning=self.log_warning)
            except Exception as exc:
                error=str(exc)
            if records:
                try:
                    destination.parent.mkdir(parents=True,exist_ok=True)
                    save_checkpoint(destination,dict(schema='dr-skew-xsr-trial-result-1',
                        source_model=trial_model()['lattice_sha256'],machine=self.owner.backend.identity,
                        coils=COILS,anchor_A=preview,requested_delta_A=goal,calibrated_plan=plan,exclusion_events=exclusions,samples=records,levels=levels,mode=mode,
                        final_settings_A=result[0] if result else None,final_readbacks_A=result[1] if result else None,
                        outcome=result[4] if result else error))
                except OSError as exc:
                    error=((error+'\n') if error else '')+f'XSR測定結果の保存に失敗しました {exc}'
            return result,error
        def done(result):
            values, error = result
            if values is not None:
                self.current, self.readings, self.origin = values[:3]
                self.trial_anchor=values[3] if len(values)>3 else None
            elif trial:self.trial_anchor=None
            if mode=='read_trial' and values is not None:self.trial_plan=values[4]
            if trial and self.trial_anchor is None:self.trial_plan=None
            if self.trial_plan and exclusions:
                self.trial_plan=dict(self.trial_plan,excluded_coils=[r['coil'] for r in exclusions[-1]['excluded']])
            self.show_values()
            if mode!='read_trial' and values is not None and len(values)>4:
                self.note.setText(values[4]);self.owner.log(values[4])
            if error:
                self.owner.error(error)
        action={'sequence':'apply','trial':'apply','read_trial':'read'}.get(mode,mode)
        self.owner.start(work, done, label=self.actions[action].text(), show_plot=False)
