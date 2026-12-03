"""Operator panel for the 68 absolute skew trim current targets."""
from hashlib import sha256
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QStandardPaths
from PyQt6.QtWidgets import QComboBox, QFormLayout, QLabel, QTableWidgetItem, QVBoxLayout, QWidget

from .beamtime_agent_gui import line, table
from .presentation import button
from .skew_targets import COILS, next_step, operate, target


class SkewTargetsPanel(QWidget):
    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.current = self.readings = self.origin = None
        key = sha256(owner.backend.identity.encode()).hexdigest()[:16]
        root = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation)
        self.path = Path(root) / 'ATF' / 'DRTuning' / f'skew68-start-{key}.json'
        layout = QVBoxLayout(self)
        self.optics = QComboBox()
        self.optics.addItem('11月26日 SD1R.4 +0.05 mm 固定bump', '26-fixed-bump')
        self.optics.addItem('11月26日 夕方', '26-evening')
        self.choice = QComboBox()
        for label, key in [
                ('3 BPM保護・小変更案の半幅', 'half'),
                ('3 BPM保護・小変更案', 'protected-small_target_A'),
                ('3 BPM保護・全電流最適化案', 'protected-full_target_A'),
                ('前回案・COD制約なし', 'unprotected_target_A')]:
            self.choice.addItem(label, key)
        form = QFormLayout()
        form.addRow('参照光学', self.optics)
        form.addRow('目標電流', self.choice)
        layout.addLayout(form)
        description = QLabel('目標は11月26日の計算による絶対設定 [A]。0.5 Aずつでは残りの電流差を同じ比率で縮めます。'
                             '取り出し3局の20 µmは参照格子での予測です。')
        description.setWordWrap(True)
        layout.addWidget(description)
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
        self.optics.currentIndexChanged.connect(self.show_values)
        self.choice.currentIndexChanged.connect(self.show_values)
        self.show_values()

    def goal(self):
        return target(self.optics.currentData(), self.choice.currentData())

    def show_values(self):
        goal = self.goal()
        step = next_step(self.current, goal) if self.current is not None else None
        for i, name in enumerate(COILS):
            self.grid.setItem(i, 0, QTableWidgetItem(name))
            for j, values in enumerate((self.origin, self.current, self.readings, step, goal), 1):
                self.grid.setItem(i, j, QTableWidgetItem('—' if values is None else f'{values[i]:+.4f}'))
        available = self.owner.backend.unit('skews') == 'A' and hasattr(self.owner.backend, 'mapping')
        for action in self.actions.values():
            action.setEnabled(available)
        self.actions['restore'].setEnabled(available and self.path.exists())
        if not available:
            message = 'このインターフェースは電源電流 [A] の設定に対応していません。'
        elif self.current is None:
            message = '「現在値を読む」で差分を確認できます。初回の変更直前に全台の開始設定を保存します。'
        else:
            distance = np.max(abs(goal-self.current))
            message = f'表示中の設定から目標まで最大 {distance:.4f} A。'
        if self.path.exists():
            message += f'　復帰用の開始電流: {self.path}'
        self.note.setText(message)

    def perform(self, mode):
        goal = self.goal()
        self.current = self.readings = self.origin = None
        self.show_values()
        def work(progress):
            try:
                result = operate(self.owner.backend, self.path, mode, goal,
                                 self.owner.service.cancel.is_set)
                return result, None
            except Exception as exc:
                # Refresh restore availability even when a partial write or readback fails.
                return None, str(exc)
        def done(result):
            values, error = result
            if values is not None:
                self.current, self.readings, self.origin = values
            self.show_values()
            if error:
                self.owner.error(error)
        self.owner.start(work, done, label=self.actions[mode].text(), show_plot=False)
