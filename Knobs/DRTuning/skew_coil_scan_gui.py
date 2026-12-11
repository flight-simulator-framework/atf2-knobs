"""Selection and measured point comparison for the single-coil skew scan."""

from datetime import datetime

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QDoubleSpinBox,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from Knobs.data_paths import DRTUNING_DIRECTORY
from .skew_targets import COILS
from .skew_coil_scan import DEFAULT_COILS, STAGES, run_scan


class SkewCoilScanPanel(QWidget):
    changed = pyqtSignal(str, str, object)

    def __init__(self, parent_panel):
        super().__init__()
        self.panel = parent_panel
        self.names = (*DEFAULT_COILS, *(n for n in COILS if n not in DEFAULT_COILS))
        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        layout.addLayout(controls)
        controls.addWidget(QLabel("Step ±"))
        self.step = QDoubleSpinBox()
        self.step.setDecimals(3)
        self.step.setRange(0.001, 10.0)
        self.step.setSingleStep(0.01)
        self.step.setValue(0.05)
        self.step.setSuffix(" A")
        controls.addWidget(self.step)
        for text, names in [("Default 4", DEFAULT_COILS), ("All", COILS), ("Clear", ())]:
            button = QPushButton(text)
            button.clicked.connect(lambda _, ns=names: self.select(ns))
            controls.addWidget(button)
        controls.addStretch()
        self.start_button = QPushButton()
        self.start_button.setProperty("primary", True)
        self.start_button.clicked.connect(self.start)
        controls.addWidget(self.start_button)
        self.grid = QTableWidget(len(self.names), 7)
        self.grid.setHorizontalHeaderLabels(
            ["Scan coil", "Status", "Baseline", "+ΔI", "−ΔI", "XSR choice", "Lowest ηy RMS"]
        )
        self.grid.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.grid.setAlternatingRowColors(True)
        self.grid.verticalHeader().hide()
        for i, n in enumerate(self.names):
            item = QTableWidgetItem(n)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            self.grid.setItem(i, 0, item)
        self.grid.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.grid)
        self.info = QLabel(
            "Each point shows XSR mean ± SEM [µm] and, after all three points, vertical dispersion RMS [mm] on common arc BPMs."
        )
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.file_label = QLabel()
        self.file_label.setWordWrap(True)
        self.file_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.file_label)
        self.select(DEFAULT_COILS)
        self.grid.itemChanged.connect(self.refresh)
        self.changed.connect(self.display)

    def selected(self):
        return [
            n
            for i, n in enumerate(self.names)
            if self.grid.item(i, 0).checkState() == Qt.CheckState.Checked
        ]

    def select(self, names):
        for i, n in enumerate(self.names):
            self.grid.item(i, 0).setCheckState(
                Qt.CheckState.Checked if n in names else Qt.CheckState.Unchecked
            )
        self.refresh()

    def refresh(self, *_):
        count = len(self.selected())
        self.start_button.setText(f"Scan selected ({count})")
        self.start_button.setEnabled(self.panel.current_control_available and count > 0)

    def display(self, coil, status, data):
        i = self.names.index(coil)
        self.grid.setItem(i, 1, QTableWidgetItem(status.split(" · ")[0] if len(status) > 42 else status))
        self.grid.item(i, 1).setToolTip(status)
        self.grid.scrollToItem(self.grid.item(i, 0))
        for j, (label, _) in enumerate(STAGES):
            if label in data:
                self.grid.setItem(i, 2 + j, QTableWidgetItem(f"{data[label]:.3f} µm"))
        if "xsr_choice" in data:
            for j, (mean, sem) in enumerate(zip(data["xsr_mean_um"], data["xsr_sem_um"])):
                rms = data["eta_y_rms_mm"]
                text = f"{mean:.3f} ± {sem:.3f} µm\n" + (f"{rms[j]:.2f} mm" if rms else "—")
                self.grid.setItem(i, 2 + j, QTableWidgetItem(text))
            self.grid.resizeRowToContents(i)
            self.grid.setItem(i, 5, QTableWidgetItem(data["xsr_choice"]))
            self.grid.item(i, 5).setToolTip(
                "Smallest XSR mean, separated from both alternatives by more than twice their combined sampling SEM."
            )
            self.grid.setItem(i, 6, QTableWidgetItem(data["dispersion_choice"]))
            self.grid.item(i, 6).setToolTip(
                f"Lowest measured RMS across {len(data['common_arc_bpms'])} common arc BPMs."
            )

    def start(self):
        selected = self.selected()
        if not selected:
            return
        owner = self.panel.owner
        fixed = set(owner.panels["skew"].options.fixed_actuators) | set(
            owner.panels["orbit"].options.fixed_actuators
        )
        excluded = tuple(owner.panels["dispersion"].options.excluded_bpms)
        step = self.step.value()
        stamp = datetime.now()
        folder = DRTUNING_DIRECTORY / f"{stamp:%Y}" / f"skew_single_scan_{stamp:%Y%m%d_%H%M%S_%f}"
        for i, n in enumerate(self.names):
            for col in range(1, self.grid.columnCount()):
                self.grid.takeItem(i, col)
            if n in selected:
                self.grid.setItem(i, 1, QTableWidgetItem("Queued"))
        self.file_label.setText(str(folder / "scan.json"))
        owner.log("Single-coil skew scan: " + str(folder))

        def work(progress):
            return run_scan(
                owner.backend,
                owner.service,
                self.panel.path,
                folder,
                selected,
                step,
                fixed,
                excluded,
                progress,
                self.changed.emit,
                owner.wait_for_measurement_decision,
            )

        def done(record):
            count = sum(v["status"] == "Done" for v in record["coils"].values())
            self.file_label.setText(
                f"{count} measured · {len(selected) - count} skipped · {folder / 'scan.json'}"
            )

        owner.start(
            work,
            done,
            label="Single-coil skew scan",
            pausable=True,
            show_plot=False,
            manual_checkpoint=folder / "scan.json",
        )
