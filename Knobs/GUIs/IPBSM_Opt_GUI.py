# -*- coding: utf-8 -*-
"""
IPBSM_Opt_GUI.py
Bayesian-optimization oriented GUI for IPBSM tuning.

Main tab:
- knob selection
- preset buttons
- large START / PAUSE / GET IPBSM buttons
- live modulation plot
- log

Config tab:
- BO / GP / stop settings
- per-knob sigma setup
"""

from __future__ import annotations

import json
import csv
import importlib.util
import sys
import traceback
import threading
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

_GUI_DIR = Path(__file__).resolve().parent
_KNOBS_DIR = _GUI_DIR.parent
_REPO_ROOT = _KNOBS_DIR.parent
for _path in (str(_KNOBS_DIR), str(_REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from Knobs import ipbsm_sigma as sigma_store
from Knobs.data_paths import FLIGHT_SIMULATOR_DATA_ROOT, OP_TEMPFILES_DIRECTORY
from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QVBoxLayout, QHBoxLayout, QFormLayout, QGridLayout,
    QLabel, QPushButton, QComboBox, QSpinBox, QDoubleSpinBox,
    QFileDialog, QGroupBox, QMessageBox, QTabWidget, QCheckBox, QDialog, QDialogButtonBox,
    QPlainTextEdit, QLineEdit, QStackedWidget, QSplitter, QScrollArea, QSizePolicy,
    QTableWidget, QTableWidgetItem, QHeaderView, QButtonGroup, QRadioButton,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

def _load_ipbsm_opt_module():
    module_name = "Knobs.IPBSM_Opt"
    if module_name in sys.modules:
        return sys.modules[module_name]
    legacy_name = "IPBSM_Opt"
    if legacy_name in sys.modules:
        return sys.modules[legacy_name]

    module_path = _KNOBS_DIR / "IPBSM_Opt.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ModuleNotFoundError(f"Could not load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    sys.modules.setdefault(legacy_name, module)
    spec.loader.exec_module(module)
    return module


_IPBSM_OPT = _load_ipbsm_opt_module()

Optimizer = _IPBSM_OPT.Optimizer
OptimizerConfig = _IPBSM_OPT.OptimizerConfig
StopFlag = _IPBSM_OPT.StopFlag
build_gf_axiswise_fit = _IPBSM_OPT.build_gf_axiswise_fit
plot_bo_gp_heatmap = _IPBSM_OPT.plot_bo_gp_heatmap
plot_results = _IPBSM_OPT.plot_results
now_tag = _IPBSM_OPT.now_tag
EPICSIPBSMController = _IPBSM_OPT.EPICSIPBSMController
DAT_CSV_COLUMNS = _IPBSM_OPT.DAT_CSV_COLUMNS
IPBSMInterface = _IPBSM_OPT.IPBSMInterface
from Knobs.ipbsm_opt_plotting import label_scan_axis, save_plot_montage
from Knobs.optimizer_workspace import OptimizerWorkspace, WORKSPACE_STYLE, TAB_STYLE, OverallProgressBar, FitPlotGallery


ZSCAN_DEFAULT_RANGE = 0.0085
ZSCAN_DEFAULT_STEP = OptimizerConfig.zscan_step
DEFAULT_IPBSM_OUTPUT_BASE_DIR = FLIGHT_SIMULATOR_DATA_ROOT / "IPBSMOpt"
IPBSM_TEMPFILES_DIR = OP_TEMPFILES_DIRECTORY
ZAY_PRESET_INIT_POINTS = 9
ZAY_PRESET_MAX_STEPS = 20
ZSCAN_KNOBS = ["Z scan knob"]
KNOB_ORDER = ["Ay", "Ey", "Coup2", "Y22", "Y24", "Y26", "Y66", "Y44", "Y46", "corrector 1", "Abe chamber"] + ZSCAN_KNOBS
SIGMA_KNOBS = [name for name in KNOB_ORDER if name not in ZSCAN_KNOBS]
LINEAR_KNOBS = ["Ay", "Ey", "Coup2"]
CORRECTOR_KNOBS = ["corrector 1", "Abe chamber"]
NONLINEAR_KNOBS = [
    name
    for name in KNOB_ORDER
    if name not in LINEAR_KNOBS and name not in CORRECTOR_KNOBS and name not in ZSCAN_KNOBS
]
ALL_KNOBS = list(KNOB_ORDER)
SIGMA_PRESET_30 = {
    "Ay": 0.25,
    "Ey": 0.2,
    "Coup2": 0.7,
    "Y22": 1.0,
    "Y24": 3.0,
    "Y26": 1.0,
    "Y66": 0.5,
    "Y44": 0.5,
    "Y46": 0.5,
    "corrector 1": 5.5,
    "Abe chamber": 5.0,
}
SIGMA_MODE_COMMON_KNOBS = {"Y22", "Y24", "Y26", "Y66", "Y44", "Y46"}
SIGMA_MODE_LINEAR_PRESETS = {
    "2-8": {"Ay": 0.7, "Ey": 0.6, "Coup2": 1.0},
    "30": {"Ay": 0.25, "Ey": 0.2, "Coup2": 0.7},
    "174": {"Ay": 0.08, "Ey": 0.06, "Coup2": 0.2},
}
SIGMA_MODE_FACTORS = {
    "2-8": 3.0,
    "30": 1.0,
    "174": 0.25,
}


def sigma_for_mode(mode: str, name: str) -> float:
    mode_key = str(mode)
    if name in ZSCAN_KNOBS:
        return ZSCAN_DEFAULT_RANGE / 2.0
    base = float(SIGMA_PRESET_30[name])
    if name in SIGMA_MODE_COMMON_KNOBS:
        return base
    linear_map = SIGMA_MODE_LINEAR_PRESETS.get(mode_key, {})
    if name in linear_map:
        return float(linear_map[name])
    factor = float(SIGMA_MODE_FACTORS.get(mode_key, 1.0))
    return base * factor
DEFAULT_SIGMAS = dict(SIGMA_PRESET_30)
for _z_name in ZSCAN_KNOBS:
    DEFAULT_SIGMAS[_z_name] = ZSCAN_DEFAULT_RANGE / 2.0
DEFAULT_ORIGINS = {
    name: 0.0 for name in KNOB_ORDER
}
DEFAULT_ORIGINS["Abe chamber"] = -0.825
DEFAULT_BOUNDS = {
    name: (-2.0 * DEFAULT_SIGMAS[name], 2.0 * DEFAULT_SIGMAS[name])
    for name in KNOB_ORDER
}
DEFAULT_BOUNDS["corrector 1"] = (-6.0, 10.0)
DEFAULT_BOUNDS["Abe chamber"] = (-10.0, 10.0)
EI_STOP_MODES = {
    "Aggressive": (3e-3, 2),
    "Standard": (1e-3, 2),
    "Careful": (3e-4, 3),
}


def default_output_base_dir() -> Path:
    return DEFAULT_IPBSM_OUTPUT_BASE_DIR


def recommended_initial_points(d: int) -> int:
    if d <= 0:
        return 3
    return max(3, 1 + 2 * d)


def recommended_max_steps(d: int, n_init: int) -> int:
    return max(n_init, 4 * d + 4)


def default_bo_budget(params: List[str]) -> tuple[int, int]:
    if set(params) == {"Ay", "Z scan knob"}:
        return ZAY_PRESET_INIT_POINTS, ZAY_PRESET_MAX_STEPS
    initial = recommended_initial_points(len(params))
    return initial, recommended_max_steps(len(params), initial)


def recommended_candidate_pool(d: int) -> int:
    if d <= 0:
        return 800
    if d >= 9:
        return 3000
    if d >= 7:
        return 2400
    if d >= 4:
        return 1600
    return 1000


class OptimizerWorker(QThread):
    progress = pyqtSignal(dict)
    finished = pyqtSignal(dict)
    failed = pyqtSignal(str)
    pause_requested = pyqtSignal(dict)

    def __init__(self, optimizer: Optimizer):
        super().__init__()
        self.optimizer = optimizer
        self._pause_event = threading.Event()
        self._pause_continue = True

    def _pause_hook(self, payload: dict) -> bool:
        self._pause_continue = True
        self._pause_event.clear()
        self.pause_requested.emit(payload)
        self._pause_event.wait()
        return self._pause_continue

    def resume_from_pause(self, should_continue: bool = True, *, remeasure_current_point: bool = False) -> None:
        if should_continue and remeasure_current_point:
            self.optimizer.request_remeasure_current_point()
        self._pause_continue = bool(should_continue)
        self._pause_event.set()

    def request_manual_pause(self) -> None:
        self.optimizer.request_manual_pause()

    def run(self):
        try:
            def cb(step, info):
                self.progress.emit({"step": step, "info": info})
            self.optimizer.progress_cb = cb
            self.optimizer.pause_hook = self._pause_hook
            out = self.optimizer.run()
            self.finished.emit(out)
        except Exception as e:
            self.failed.emit(str(e) + "\n" + traceback.format_exc())


class ClickOpenComboBox(QComboBox):
    """Combo box that opens popup when the box body is clicked."""

    def mousePressEvent(self, event):  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            # Defer popup until release so click-to-select behaves normally.
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self.showPopup()
            event.accept()
            return
        super().mouseReleaseEvent(event)


class GFSigmaDialog(QDialog):
    """Preview all target modes before saving any axis."""

    CHOOSE_RUN = 2

    def __init__(self, parent, folder, source, fits, limits):
        super().__init__(parent)
        self.setWindowTitle("Update sigma from GF")
        self.setStyleSheet(WORKSPACE_STYLE + """
            QDialog { background: white; }
            QLabel[heading="true"] { font-size: 16px; font-weight: 700; }
            QLabel[source="true"] { color: #125a96; font-weight: 600; }
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(14)
        title = QLabel(f"{folder.name}   /   {source}°")
        title.setToolTip(str(folder))
        title.setProperty("heading", True)
        layout.addWidget(title)
        layout.addWidget(QLabel("Select axes to save across all modes. Each axis uses its original preset ratios."))
        grid = QGridLayout()
        grid.setHorizontalSpacing(22)
        grid.setVerticalSpacing(9)
        layout.addLayout(grid)
        grid.addWidget(QLabel("Axis"), 0, 0)
        grid.addWidget(QLabel("GF fit σ"), 0, 1)
        for col, mode in enumerate(sigma_store.MODES, 2):
            label = QLabel(f"{mode}°" + ("  (source)" if mode == source else ""))
            label.setProperty("source", mode == source)
            grid.addWidget(label, 0, col)

        self.checks = {}
        self.proposals = {}
        for row, (name, sigma) in enumerate(fits.items(), 1):
            check = QCheckBox(name)
            self.checks[name] = check
            grid.addWidget(check, row, 0)
            grid.addWidget(QLabel(f"{sigma:.6g}"), row, 1)
            low, high, digits = limits[name]
            values = {}
            for col, mode in enumerate(sigma_store.MODES, 2):
                ratio = sigma_for_mode(mode, name) / sigma_for_mode(source, name)
                raw = sigma * ratio
                value = round(raw, digits)
                suffix = "" if source == mode else f"  (×{ratio:.4g})"
                label = QLabel(f"{value:.{digits}f}{suffix}")
                label.setToolTip(f"GF σ × {ratio:.6g}")
                label.setProperty("source", mode == source)
                if not low <= raw <= high:
                    label.setText("Out of range")
                    label.setStyleSheet("color: #a32020;")
                else:
                    values[mode] = value
                grid.addWidget(label, row, col)
            valid = len(values) == len(sigma_store.MODES)
            check.setEnabled(valid)
            check.setChecked(valid)
            self.proposals[name] = values

        note = QLabel("Only valid GF fits are shown. Unchecked axes stay unchanged.\n"
                      "Apply saves these settings for future scans without moving the machine.")
        note.setStyleSheet("color: #526479;")
        layout.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.browse = buttons.addButton("Choose another run…", QDialogButtonBox.ButtonRole.ActionRole)
        self.browse.clicked.connect(lambda: self.done(self.CHOOSE_RUN))
        self.apply_btn = buttons.addButton("Apply", QDialogButtonBox.ButtonRole.AcceptRole)
        self.apply_btn.setStyleSheet("QPushButton:enabled {background: #146c56; color: white; font-weight: 600;}")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        for check in self.checks.values():
            check.toggled.connect(self._update_apply)
        self._update_apply()

    def _update_apply(self):
        self.apply_btn.setEnabled(any(c.isChecked() for c in self.checks.values()))

    def selected(self):
        return {name: self.proposals[name] for name, box in self.checks.items() if box.isChecked()}


class ExtendBODialog(QDialog):
    """Confirm the additional budget before starting a separate BO run."""

    def __init__(self, parent, source: Path, saved: dict, count: int, maximum: int):
        super().__init__(parent)
        self.setWindowTitle("Extend BO")
        self.setStyleSheet(WORKSPACE_STYLE + """
            QDialog { background: white; }
            QSpinBox { min-height: 28px; padding-left: 6px;
                       border: 1px solid #418bca; border-radius: 4px; }
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)
        title = QLabel(source.parent.name)
        title.setStyleSheet("font-size: 16px; font-weight: 700;")
        title.setToolTip(str(source))
        layout.addWidget(title)
        layout.addWidget(QLabel(f"{saved['scan_mode_label']}°   /   {', '.join(saved['params'])}   /   EI"))
        form = QFormLayout()
        form.setVerticalSpacing(10)
        self.additional = QSpinBox()
        self.additional.setRange(1, maximum)
        self.additional.setValue(min(10, maximum))
        self.additional.setToolTip(f"Up to {maximum} additional points are available.")
        form.addRow("Additional points" if maximum >= 10 else f"Additional points (max {maximum})",
                    self.additional)
        self.total = QLabel()
        self.total.setStyleSheet("font-weight: 600; color: #125a96;")
        form.addRow("Max total steps", self.total)
        layout.addLayout(form)

        def show_total(value):
            self.total.setText(f"{count} saved + {value} new = {count + value}")

        self.additional.valueChanged.connect(show_total)
        show_total(self.additional.value())
        layout.addWidget(QLabel("EI early stopping is enabled. The run may finish sooner."))
        note = QLabel("BO will use all saved points and the saved machine origin.\n"
                      "Results will be saved in a new folder.")
        note.setStyleSheet("color: #526479;")
        layout.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        start = buttons.addButton("Start extension", QDialogButtonBox.ButtonRole.AcceptRole)
        start.setAutoDefault(False)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setDefault(True)
        start.setStyleSheet("background: #146c56; color: white; font-weight: 600;")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.additional.setFocus()
        self.additional.selectAll()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("IPBSM Bayesian Optimization")

        self._rf_popup = None
        self.interface = IPBSMInterface()
        self.stop_flag = StopFlag()
        self.worker: Optional[OptimizerWorker] = None
        self.last_out_dir: Optional[Path] = None
        self.last_run_cfg: Optional[OptimizerConfig] = None
        self.current_measurements_csv: Optional[Path] = None
        self.live_eval_index: List[int] = []
        self.live_modulation: List[float] = []
        self.live_best: List[float] = []
        self.live_average: List[float] = []
        self.live_average_limit: Optional[float] = None
        self.live_chosen_by: List[str] = []
        self.live_discarded_eval_index: List[int] = []
        self.live_discarded_modulation: List[float] = []
        self.live_discarded_average: List[float] = []
        self.live_discarded_chosen_by: List[str] = []
        self.resume_discarded_rows: List[Dict[str, Any]] = []
        self.bo1d_trace: Optional[Dict[str, Any]] = None
        self._bo_budgets: Dict[str, tuple[int, int]] = {}
        self._bo_budget_key = ""
        self.current_machine_origin: Optional[Dict[str, Any]] = None
        self._zscan_display_lock: Optional[Dict[str, Any]] = None
        self._active_scan_knobs: List[str] = []
        self._done_scan_knobs: List[str] = []
        self._run_selected_knobs: List[str] = []
        self._run_state_channels: List[str] = []
        self._run_initial_values: Dict[str, float] = {}
        self._run_current_values: Dict[str, float] = {}
        self._run_final_values: Dict[str, float] = {}
        self._run_best_y: float = float("-inf")
        self._run_controller: Optional[Any] = None
        self._measurement_position = {}
        self._measurement_blink_on = False
        self._measurement_blink_timer = QTimer(self)
        self._measurement_blink_timer.setInterval(450)
        self._measurement_blink_timer.timeout.connect(self._blink_measurement_position)
        self._scan_blink_on: bool = False
        self._scan_blink_timer = QTimer(self)
        self._scan_blink_timer.setInterval(450)
        self._scan_blink_timer.timeout.connect(self._on_scan_blink_timer)

        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)

        self.tabs = QTabWidget()
        self.tabs.setStyleSheet(TAB_STYLE)
        outer.addWidget(self.tabs)

        self.main_tab = QWidget()
        self.config_tab = QWidget()
        self.tabs.addTab(self.main_tab, "Main")
        self.tabs.addTab(self.config_tab, "Config")

        self._build_main_tab()
        self._build_config_tab()
        self._connect_signals()
        self._init_sigma_settings()
        self._apply_knob_preset(LINEAR_KNOBS)
        self._update_method_visibility()
        self._update_stop_summary()
        self._set_active_scan_knobs([])
        self._set_run_knob_state_params([])
        self._refresh_zscan_status_label()
        self._redraw_live_plot()

    def _set_status(self, text: str, *, state: str = "info") -> None:
        if not hasattr(self, "status_lbl"):
            return
        state_key = str(state or "info").lower()
        palette = {
            "idle": ("#374151", "#e5e7eb", "#9ca3af"),
            "running": ("#14532d", "#dcfce7", "#22c55e"),
            "paused": ("#713f12", "#fef3c7", "#f59e0b"),
            "warning": ("#7c2d12", "#ffedd5", "#fb923c"),
            "error": ("#7f1d1d", "#fee2e2", "#ef4444"),
            "success": ("#1e3a8a", "#dbeafe", "#3b82f6"),
            "info": ("#1f2937", "#e5e7eb", "#9ca3af"),
        }
        fg, bg, bd = palette.get(state_key, palette["info"])
        self.status_lbl.setText(text)
        self.status_lbl.setStyleSheet(
            "QLabel#statusBadge {"
            f"font-size: 17px; font-weight: 600; color: {fg}; "
            f"background: {bg}; border: 2px solid {bd}; "
            "border-radius: 10px; padding: 8px 14px;"
            "}"
        )

    def _build_main_tab(self):
        root = QVBoxLayout(self.main_tab)
        root.setContentsMargins(8, 8, 8, 8)
        self.workspace = OptimizerWorkspace()
        root.addWidget(self.workspace)
        layout = self.workspace.controls_layout
        monitor = self.workspace.monitor_layout
        self.main_tab.setStyleSheet(WORKSPACE_STYLE +
            "QCheckBox[knobCheck=\"true\"][scanActive=\"true\"] { "
            "background: #fff4ce; border: 1px solid #f59e0b; border-radius: 6px; padding: 2px 8px; } "
            "QCheckBox[knobCheck=\"true\"][scanActive=\"true\"][scanBlink=\"true\"] { "
            "background: #f59e0b; color: #111827; font-weight: 600; } "
            "QCheckBox[knobCheck=\"true\"][scanDone=\"true\"] { "
            "background: #dcfce7; border: 1px solid #22c55e; border-radius: 6px; "
            "padding: 2px 8px; color: #166534; font-weight: 850; } "
            "QCheckBox[knobCheck=\"true\"][scanWaiting=\"true\"] { "
            "background: #e5e7eb; border: 1px solid #9ca3af; border-radius: 6px; "
            "padding: 2px 8px; color: #374151; font-weight: 700; } "
        )

        knob_group = QGroupBox("Knobs To Scan")
        layout.addWidget(knob_group)
        knob_layout = QVBoxLayout(knob_group)

        preset_row = QGridLayout()
        self.linear_preset_btn = QPushButton("Linear Knobs")
        self.nonlinear_preset_btn = QPushButton("Nonlinear Knobs")
        self.corrector_preset_btn = QPushButton("Corrector Knobs")
        self.zay_preset_btn = QPushButton("Z and Ay")
        self.selected_knobs_lbl = QLabel("")
        preset_button_css = (
            "QPushButton { font-size: 14px; font-weight: 700; padding: 5px 8px; min-height: 28px; }"
        )
        self.linear_preset_btn.setStyleSheet(
            preset_button_css + " QPushButton { background: #0f5c7a; color: white; }"
        )
        self.nonlinear_preset_btn.setStyleSheet(
            preset_button_css + " QPushButton { background: #9b3d1f; color: white; }"
        )
        self.corrector_preset_btn.setStyleSheet(
            preset_button_css + " QPushButton { background: #5a4aa3; color: white; }"
        )
        self.zay_preset_btn.setStyleSheet(
            preset_button_css + " QPushButton { background: #8a5a12; color: white; }"
        )
        self.selected_knobs_lbl.setStyleSheet("font-size: 14px; font-weight: 600; color: #0f172a;")
        self.selected_knobs_lbl.setVisible(False)
        preset_row.addWidget(self.linear_preset_btn, 0, 0)
        preset_row.addWidget(self.nonlinear_preset_btn, 0, 1)
        preset_row.addWidget(self.corrector_preset_btn, 1, 0)
        self.corrector_preset_btn.hide()
        preset_row.addWidget(self.zay_preset_btn, 1, 0, 1, 2)
        preset_row.addWidget(self.selected_knobs_lbl, 2, 0, 1, 2)
        knob_layout.addLayout(preset_row)

        self.knob_checks: Dict[str, QCheckBox] = {}

        linear_group = QGroupBox("Linear Knobs")
        linear_layout = QGridLayout(linear_group)
        knob_layout.addWidget(linear_group)
        for idx, name in enumerate(LINEAR_KNOBS):
            box = QCheckBox(name)
            box.setProperty("knobCheck", True)
            box.setProperty("scanActive", False)
            box.setProperty("scanBlink", False)
            box.setProperty("scanDone", False)
            box.setProperty("scanWaiting", False)
            self.knob_checks[name] = box
            linear_layout.addWidget(box, idx // 3, idx % 3)

        nonlinear_group = QGroupBox("Nonlinear Knobs")
        nonlinear_layout = QGridLayout(nonlinear_group)
        knob_layout.addWidget(nonlinear_group)
        for idx, name in enumerate(NONLINEAR_KNOBS):
            box = QCheckBox(name)
            box.setProperty("knobCheck", True)
            box.setProperty("scanActive", False)
            box.setProperty("scanBlink", False)
            box.setProperty("scanDone", False)
            box.setProperty("scanWaiting", False)
            self.knob_checks[name] = box
            nonlinear_layout.addWidget(box, idx // 3, idx % 3)

        corrector_group = QGroupBox("Corrector Knobs")
        corrector_layout = QGridLayout(corrector_group)
        knob_layout.addWidget(corrector_group)
        corrector_group.hide()
        for idx, name in enumerate(CORRECTOR_KNOBS):
            box = QCheckBox(name)
            box.setProperty("knobCheck", True)
            box.setProperty("scanActive", False)
            box.setProperty("scanBlink", False)
            box.setProperty("scanDone", False)
            box.setProperty("scanWaiting", False)
            self.knob_checks[name] = box
            corrector_layout.addWidget(box, idx // 2, idx % 2)

        zscan_group = QGroupBox("Z Scan Knob")
        zscan_layout = QGridLayout(zscan_group)
        knob_layout.addWidget(zscan_group)
        for name in ZSCAN_KNOBS:
            box = QCheckBox(name)
            box.setProperty("knobCheck", True)
            box.setProperty("scanActive", False)
            box.setProperty("scanBlink", False)
            box.setProperty("scanDone", False)
            box.setProperty("scanWaiting", False)
            self.knob_checks[name] = box
            zscan_layout.addWidget(box, 0, 0)
        self.zscan_method_lbl = QLabel("Method")
        self.zscan_method_lbl.setStyleSheet("font-weight: 700; color: #1f2937;")
        zscan_layout.addWidget(self.zscan_method_lbl, 0, 1)
        self.zscan_method_group = QButtonGroup(self)
        self.zscan_method_bo = QRadioButton("BO")
        self.zscan_method_gf = QRadioButton("GF")
        self.zscan_method_group.addButton(self.zscan_method_bo)
        self.zscan_method_group.addButton(self.zscan_method_gf)
        self.zscan_method_bo.setChecked(True)
        zscan_layout.addWidget(self.zscan_method_bo, 0, 2)
        zscan_layout.addWidget(self.zscan_method_gf, 0, 3)
        self.zscan_status_lbl = QLabel("")
        self.zscan_status_lbl.setStyleSheet("color: #3f4a54;")
        self.zscan_status_lbl.setWordWrap(True)
        zscan_layout.addWidget(self.zscan_status_lbl, 1, 0, 1, 4)
        zscan_layout.setColumnStretch(0, 1)

        ctrl_group = QGroupBox("Run Control")
        layout.addWidget(ctrl_group)
        ctrl_layout = QVBoxLayout(ctrl_group)

        quick_row = QGridLayout()
        self.main_method_box = ClickOpenComboBox()
        self.main_method_box.addItems(["BO", "Sequential"])
        self.main_method_box.setEditable(True)
        self.main_method_box.lineEdit().setReadOnly(True)
        self.main_method_box.lineEdit().setAlignment(Qt.AlignmentFlag.AlignCenter)
        for i in range(self.main_method_box.count()):
            self.main_method_box.setItemData(i, Qt.AlignmentFlag.AlignCenter, Qt.ItemDataRole.TextAlignmentRole)
        self.main_method_box.setStyleSheet(
            "QComboBox { font-size: 14px; font-weight: 600; min-height: 26px; padding: 2px 10px; }"
        )
        self.main_sigma_mode_box = ClickOpenComboBox()
        self.main_sigma_mode_box.addItems(["2-8", "30", "174"])
        self.main_sigma_mode_box.setCurrentText("30")
        self.main_sigma_mode_box.setEditable(True)
        self.main_sigma_mode_box.lineEdit().setReadOnly(True)
        self.main_sigma_mode_box.lineEdit().setAlignment(Qt.AlignmentFlag.AlignCenter)
        for i in range(self.main_sigma_mode_box.count()):
            self.main_sigma_mode_box.setItemData(i, Qt.AlignmentFlag.AlignCenter, Qt.ItemDataRole.TextAlignmentRole)
        self.main_sigma_mode_box.setStyleSheet(
            "QComboBox { font-size: 14px; font-weight: 600; min-height: 26px; padding: 2px 10px; }"
        )
        method_lbl = QLabel("Method")
        method_lbl.setStyleSheet("font-size: 14px; font-weight: 600; color: #111827;")
        sigma_lbl = QLabel("Crossing Angle")
        sigma_lbl.setStyleSheet("font-size: 14px; font-weight: 600; color: #111827;")
        quick_row.addWidget(method_lbl, 0, 0)
        quick_row.addWidget(self.main_method_box, 0, 1)
        quick_row.addWidget(sigma_lbl, 1, 0)
        quick_row.addWidget(self.main_sigma_mode_box, 1, 1)
        quick_row.setColumnStretch(1, 1)
        ctrl_layout.addLayout(quick_row)

        button_row = QHBoxLayout()

        self.run_btn = QPushButton("START")
        self.stop_btn = QPushButton("PAUSE")
        self.reset_initial_btn = QPushButton("Reset To Initial")
        self.stop_btn.setEnabled(False)

        big_button_css = (
            "QPushButton { font-size: 15px; font-weight: 700; padding: 6px 10px; min-height: 30px; }"
        )
        self.run_btn.setStyleSheet(big_button_css + " QPushButton { background: #1f7a1f; color: white; }")
        self.stop_btn.setStyleSheet(big_button_css + " QPushButton { background: #a32020; color: white; }")
        self.reset_initial_btn.setStyleSheet(
            "QPushButton { font-size: 13px; font-weight: 700; padding: 6px 10px; min-height: 28px; background: #585f66; color: white; }"
        )
        button_row.addWidget(self.run_btn)
        button_row.addWidget(self.stop_btn)
        button_row.addWidget(self.reset_initial_btn)
        ctrl_layout.addLayout(button_row)

        self.extend_bo_btn = QPushButton("Extend BO…")
        self.extend_bo_btn.setToolTip("Choose a saved BO run folder and add measurements without repeating the last point.")
        ctrl_layout.addWidget(self.extend_bo_btn)

        resume_group = QGroupBox("Resume From Interrupted Run")
        layout.addWidget(resume_group)
        resume_layout = QHBoxLayout(resume_group)
        self.resume_file_edit = QLineEdit()
        self.resume_file_edit.setPlaceholderText("Select previous measurements.csv to continue from its saved data")
        self.resume_file_browse_btn = QPushButton("Browse...")
        self.resume_file_clear_btn = QPushButton("Clear")
        resume_layout.addWidget(self.resume_file_edit, stretch=1)
        resume_layout.addWidget(self.resume_file_browse_btn)
        resume_layout.addWidget(self.resume_file_clear_btn)

        self.status_lbl = QLabel("")
        self.status_lbl.setObjectName("statusBadge")
        self.status_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_lbl.setMinimumHeight(48)
        self.status_lbl.setWordWrap(True)
        self.status_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        monitor.addWidget(self.status_lbl)
        self.total_progress = OverallProgressBar()
        monitor.addWidget(self.total_progress)
        self._set_status("Status: IDLE", state="idle")

        plot_group = QGroupBox("Live plots / Results")
        monitor.addWidget(plot_group, stretch=1)
        plot_layout = QVBoxLayout(plot_group)
        self.main_view_stack = QStackedWidget()
        plot_layout.addWidget(self.main_view_stack)

        live_view = QWidget()
        live_layout = QVBoxLayout(live_view)
        live_layout.setContentsMargins(0, 0, 0, 0)
        self.fig = Figure(figsize=(9, 6), layout="constrained")
        self.canvas = FigureCanvas(self.fig)
        self.ax_live = self.fig.add_subplot(211)
        self.ax_live_avg = self.fig.add_subplot(212, sharex=self.ax_live)
        self.plot_splitter = QSplitter(Qt.Orientation.Vertical)
        self.plot_splitter.setChildrenCollapsible(False)
        self.canvas.setMinimumHeight(230)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.plot_splitter.addWidget(self.canvas)
        live_layout.addWidget(self.plot_splitter)
        self.bo1d_fig = Figure(figsize=(9, 5.2), layout="constrained")
        self.bo1d_canvas = FigureCanvas(self.bo1d_fig)
        self.bo1d_ax_obj = self.bo1d_fig.add_subplot(211)
        self.bo1d_ax_acq = self.bo1d_fig.add_subplot(212, sharex=self.bo1d_ax_obj)
        self.bo1d_canvas.setVisible(False)
        self.bo1d_canvas.setMinimumHeight(210)
        self.bo1d_canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.plot_splitter.addWidget(self.bo1d_canvas)
        self.plot_splitter.setSizes([420, 300])
        self.main_view_stack.addWidget(live_view)

        self.gallery_widget = FitPlotGallery()
        self.gallery_grid = self.gallery_widget.grid
        self.main_view_stack.addWidget(self.gallery_widget)

        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.workspace.add_log(self.log_box)

        self.result_lbl = QLabel("Result: -")
        self.result_lbl.setObjectName("resultBadge")
        self.result_lbl.setWordWrap(True)
        self.result_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.result_lbl.setStyleSheet(
            "QLabel#resultBadge { "
            "font-size: 13px; font-weight: 700; color: #0f172a; "
            "background: #ecf5ff; border: 1px solid #bfdbfe; border-radius: 8px; "
            "padding: 6px 8px; }"
        )
        self.result_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        monitor.addWidget(self.result_lbl)

        state_group = QGroupBox("Machine Setpoint State (Initial / Current)")
        state_layout = QVBoxLayout(state_group)
        self.knob_state_table = QTableWidget(0, 3)
        self.knob_state_table.setHorizontalHeaderLabels(["Channel", "Initial", "Current"])
        self.knob_state_table.verticalHeader().setVisible(False)
        self.knob_state_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.knob_state_table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.knob_state_table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.knob_state_table.setAlternatingRowColors(True)
        hdr = self.knob_state_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in (1, 2):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.knob_state_table.setMinimumHeight(160)
        state_layout.addWidget(self.knob_state_table)
        # Keep setpoint details accessible without taking space from the plot grid.
        self.workspace.controls_layout.addWidget(state_group)

    def _build_config_tab(self):
        self.config_tab.setStyleSheet(WORKSPACE_STYLE)
        outer = QVBoxLayout(self.config_tab)
        self.config_scroll = QScrollArea()
        self.config_scroll.setWidgetResizable(True)
        page = QWidget()
        self.config_scroll.setWidget(page)
        outer.addWidget(self.config_scroll)
        layout = QVBoxLayout(page)
        layout.setSpacing(10)

        monitoring_group = QGroupBox("Monitoring")
        layout.addWidget(monitoring_group)
        monitoring_form = QFormLayout(monitoring_group)

        # Keep saved configuration fields alive, outside the operator-facing UI.
        cfg_group = QGroupBox("Optimization Settings")
        layout.addWidget(cfg_group)
        cfg_group.hide()
        form = QFormLayout(cfg_group)
        form.setContentsMargins(14, 12, 14, 12)
        form.setHorizontalSpacing(18)
        form.setVerticalSpacing(8)
        self.cfg_form = form

        self.method_box = QComboBox()
        self.method_box.addItems(["BO", "Sequential"])
        self.method_box.setCurrentText("BO")

        self.acq_box = QComboBox()
        self.acq_box.addItems(["EI"])
        self.acq_box.setEnabled(False)

        self.kernel_box = QComboBox()
        self.kernel_box.addItems(["rbf", "matern52", "matern32"])
        self.kernel_box.setCurrentText("rbf")

        self.hyperparameter_mode_box = QComboBox()
        self.hyperparameter_mode_box.addItems(["legacy_fixed", "learned_fixed"])
        self.hyperparameter_mode_box.setCurrentText("learned_fixed")
        self.hyperparameter_mode_box.setToolTip(
            "learned_fixed: fixed BO2026 length-scale presets for Z and Ay+Z; "
            "other axes use their configured sigma, with a two-step minimum. "
            "legacy_fixed: configured ARD length scales or sigma. Neither mode fits hyperparameters during a run."
        )
        self.zscan_kernel_box = QComboBox()
        self.zscan_kernel_box.addItems(["rbf", "matern52", "matern32"])
        self.zscan_initial_points_box = QSpinBox()
        self.zscan_initial_points_box.setRange(3, 5)
        self.zscan_initial_points_box.setSingleStep(2)
        self.zscan_initial_points_box.setValue(3)

        self.bounds_sigma_mult = QDoubleSpinBox()
        self.bounds_sigma_mult.setRange(0.5, 10.0)
        self.bounds_sigma_mult.setDecimals(2)
        self.bounds_sigma_mult.setValue(2.0)

        self.knob_step = QDoubleSpinBox()
        self.knob_step.setRange(0.001, 1.0)
        self.knob_step.setDecimals(3)
        self.knob_step.setSingleStep(0.01)
        self.knob_step.setValue(0.01)

        self.zscan_range = QDoubleSpinBox()
        self.zscan_range.setDecimals(4)
        self.zscan_range.setRange(0.0001, 1.0)
        self.zscan_range.setSingleStep(0.0005)
        self.zscan_range.setValue(ZSCAN_DEFAULT_RANGE)

        self.zscan_step = QDoubleSpinBox()
        self.zscan_step.setDecimals(4)
        self.zscan_step.setRange(0.0001, 1.0)
        self.zscan_step.setSingleStep(0.0001)
        self.zscan_step.setValue(ZSCAN_DEFAULT_STEP)

        self.zscan_sigma_box = QDoubleSpinBox()
        self.zscan_sigma_box.setDecimals(4)
        self.zscan_sigma_box.setRange(0.0001, 1.0)
        self.zscan_sigma_box.setSingleStep(0.0001)
        self.zscan_sigma_box.setValue(float(DEFAULT_SIGMAS["Z scan knob"]))

        self.output_dir_edit = QLineEdit(str(default_output_base_dir()))
        self.output_dir_browse_btn = QPushButton("Browse...")

        self.bo_budget_group = QGroupBox("BO steps")
        layout.addWidget(self.bo_budget_group)
        budget_layout = QGridLayout(self.bo_budget_group)
        self.n_init = QSpinBox()
        self.n_init.setRange(1, 200)
        self.bo_max_steps = QSpinBox()
        self.bo_max_steps.setRange(1, 999)
        for box in (self.n_init, self.bo_max_steps):
            box.setKeyboardTracking(False)
        self.bo_defaults_btn = QPushButton("Use defaults")
        self.bo_budget_hint = QLabel()
        self.bo_budget_hint.setWordWrap(True)
        self.bo_budget_hint.setStyleSheet("color: #5c6670;")
        budget_layout.addWidget(QLabel("Initial points"), 0, 0)
        budget_layout.addWidget(self.n_init, 0, 1)
        budget_layout.addWidget(QLabel("Max total steps"), 0, 2)
        budget_layout.addWidget(self.bo_max_steps, 0, 3)
        budget_layout.addWidget(self.bo_defaults_btn, 0, 4)
        budget_layout.setColumnStretch(5, 1)
        budget_layout.addWidget(self.bo_budget_hint, 1, 0, 1, 6)

        self.gf_axis_max_steps = QSpinBox()
        self.gf_axis_max_steps.setRange(3, 999)
        self.gf_axis_max_steps.setValue(7)

        self.stop_modulation_enabled = QCheckBox("Enable")
        self.stop_modulation_enabled.setChecked(False)
        self.stop_modulation = QDoubleSpinBox()
        self.stop_modulation.setRange(0.0, 1.0)
        self.stop_modulation.setDecimals(4)
        self.stop_modulation.setValue(0.75)
        self.stop_modulation.setEnabled(False)

        self.stop_sigma_ratio = QDoubleSpinBox()
        self.stop_sigma_ratio.setRange(1e-3, 1.0)
        self.stop_sigma_ratio.setDecimals(4)
        self.stop_sigma_ratio.setValue(0.20)

        self.avg_pause_ratio = QDoubleSpinBox()
        self.avg_pause_ratio.setRange(0.0, 1.0)
        self.avg_pause_ratio.setDecimals(3)
        self.avg_pause_ratio.setValue(0.80)

        self.ucb_beta = QDoubleSpinBox()
        self.ucb_beta.setRange(0.0, 50.0)
        self.ucb_beta.setDecimals(3)
        self.ucb_beta.setValue(2.0)

        self.ei_xi = QDoubleSpinBox()
        self.ei_xi.setRange(0.0, 1.0)
        self.ei_xi.setDecimals(4)
        self.ei_xi.setValue(0.0)

        self.gp_sig = QDoubleSpinBox()
        self.gp_sig.setRange(1e-6, 10.0)
        self.gp_sig.setDecimals(4)
        self.gp_sig.setValue(0.15)

        self.gp_noise = QDoubleSpinBox()
        self.gp_noise.setRange(1e-12, 1e-1)
        self.gp_noise.setDecimals(10)
        self.gp_noise.setValue(1e-4)

        self.ei_stop_enabled = QCheckBox("Enable")
        self.ei_stop_enabled.setChecked(True)
        self.ei_stop_mode_box = QComboBox()
        self.ei_stop_mode_box.addItems([*EI_STOP_MODES, "Custom"])
        self.ei_stop_mode_box.setCurrentText("Standard")
        self.ei_stop_threshold = QDoubleSpinBox()
        self.ei_stop_threshold.setDecimals(6)
        self.ei_stop_threshold.setRange(0.0, 1.0)
        self.ei_stop_threshold.setSingleStep(0.0001)
        self.ei_stop_threshold.setValue(EI_STOP_MODES["Standard"][0])
        self.ei_stop_patience = QSpinBox()
        self.ei_stop_patience.setRange(1, 1000)
        self.ei_stop_patience.setValue(EI_STOP_MODES["Standard"][1])
        self.ei_stop_hint_lbl = QLabel(
            "Stop when candidate max EI stays below the threshold. "
            "Absolute modulation units: 0.001 = 0.1 percentage point. Initial points are excluded from EI checks."
        )
        self.ei_stop_hint_lbl.setWordWrap(True)
        self.ei_stop_hint_lbl.setStyleSheet("color: #5c6670;")

        form.addRow("Method", self.method_box)
        form.addRow("Acquisition", self.acq_box)
        form.addRow("GP kernel", self.kernel_box)
        form.addRow("GP hyperparameter mode", self.hyperparameter_mode_box)
        form.addRow("Z-scan kernel", self.zscan_kernel_box)
        form.addRow("Z-scan initial points", self.zscan_initial_points_box)
        form.addRow("Bounds = +/- n sigma", self.bounds_sigma_mult)
        form.addRow("Knob step", self.knob_step)
        out_row = QWidget()
        out_layout = QHBoxLayout(out_row)
        out_layout.setContentsMargins(0, 0, 0, 0)
        out_layout.addWidget(self.output_dir_edit, stretch=1)
        out_layout.addWidget(self.output_dir_browse_btn)
        form.addRow("Save directory", out_row)
        form.addRow("Sequential axis max steps", self.gf_axis_max_steps)
        self.stop_mod_row = QWidget()
        stop_layout = QHBoxLayout(self.stop_mod_row)
        stop_layout.setContentsMargins(0, 0, 0, 0)
        stop_layout.addWidget(self.stop_modulation_enabled)
        stop_layout.addWidget(self.stop_modulation)
        form.addRow("Stop modulation", self.stop_mod_row)
        form.addRow("Sequential stop sigma ratio", self.stop_sigma_ratio)
        monitoring_form.addRow("Average pause ratio", self.avg_pause_ratio)
        form.addRow("UCB beta", self.ucb_beta)
        form.addRow("EI xi", self.ei_xi)
        form.addRow("GP signal variance", self.gp_sig)
        form.addRow("GP noise variance", self.gp_noise)
        self.ei_stop_row = QWidget()
        ei_stop_layout = QHBoxLayout(self.ei_stop_row)
        ei_stop_layout.setContentsMargins(0, 0, 0, 0)
        ei_stop_layout.addWidget(self.ei_stop_enabled)
        ei_stop_layout.addWidget(self.ei_stop_mode_box)
        form.addRow("EI stop rule", self.ei_stop_row)
        self.ei_stop_values_row = QWidget()
        ei_values_layout = QHBoxLayout(self.ei_stop_values_row)
        ei_values_layout.setContentsMargins(0, 0, 0, 0)
        ei_values_layout.addWidget(QLabel("Threshold"))
        ei_values_layout.addWidget(self.ei_stop_threshold)
        ei_values_layout.addWidget(QLabel("Consecutive checks"))
        ei_values_layout.addWidget(self.ei_stop_patience)
        form.addRow("EI stop settings", self.ei_stop_values_row)
        form.addRow("EI stop guide", self.ei_stop_hint_lbl)

        sigma_group = QGroupBox("Representative Sigma Per Axis")
        layout.addWidget(sigma_group)
        sigma_layout = QVBoxLayout(sigma_group)
        sigma_layout.setContentsMargins(14, 12, 14, 12)
        sigma_layout.setSpacing(8)
        sigma_mode_row = QHBoxLayout()
        sigma_mode_row.addWidget(QLabel("Mode"))
        self.sigma_mode_box = QComboBox()
        self.sigma_mode_box.addItems(["2-8", "30", "174"])
        self.sigma_mode_box.setCurrentText("30")
        sigma_mode_row.addWidget(self.sigma_mode_box)
        self.gf_sigma_btn = QPushButton("Update σ from GF…")
        self.gf_sigma_btn.setToolTip("Preview the latest GF fit in this mode or choose a saved run.")
        self.gf_sigma_btn.clicked.connect(self._update_sigma_from_gf)
        self.reset_sigma_btn = QPushButton("Reset σ…")
        self.reset_sigma_btn.clicked.connect(self._reset_sigmas)
        sigma_mode_row.addWidget(self.gf_sigma_btn)
        sigma_mode_row.addWidget(self.reset_sigma_btn)
        sigma_mode_row.addStretch(1)
        sigma_layout.addLayout(sigma_mode_row)
        self.sigma_note = QLabel()
        self.sigma_note.setWordWrap(True)
        self.sigma_note.setStyleSheet("color: #526479;")
        sigma_layout.addWidget(self.sigma_note)

        sigma_form = QFormLayout()
        sigma_form.setHorizontalSpacing(18)
        sigma_form.setVerticalSpacing(6)
        sigma_layout.addLayout(sigma_form)
        self.sigma_boxes: Dict[str, QDoubleSpinBox] = {}
        for name in SIGMA_KNOBS:
            box = QDoubleSpinBox()
            box.setRange(0.01, 100.0)
            box.setDecimals(3)
            box.setSingleStep(0.01)
            box.setValue(DEFAULT_SIGMAS[name])
            box.setMaximumWidth(120)
            self.sigma_boxes[name] = box
            sigma_form.addRow(f"sigma[{name}]", box)
            if name in CORRECTOR_KNOBS:
                self._set_form_row_visible(sigma_form, box, False)

        zscan_group = QGroupBox("Z Scan (mm)")
        sigma_layout.addWidget(zscan_group)
        zscan_param_layout = QGridLayout(zscan_group)
        zscan_param_layout.setContentsMargins(12, 10, 12, 10)
        zscan_param_layout.setHorizontalSpacing(10)
        zscan_param_layout.setVerticalSpacing(6)
        zscan_param_layout.addWidget(QLabel("Knob"), 0, 0)
        zscan_param_layout.addWidget(QLabel("Sigma (GF)"), 0, 1)
        self.zscan_range_title = QLabel("Range (±)")
        zscan_param_layout.addWidget(self.zscan_range_title, 0, 2)
        zscan_param_layout.addWidget(QLabel("Step"), 0, 3)
        zscan_param_layout.addWidget(QLabel("Z scan knob"), 1, 0)
        zscan_param_layout.addWidget(self.zscan_sigma_box, 1, 1)
        zscan_param_layout.addWidget(self.zscan_range, 1, 2)
        self.zscan_gf_range = QLabel()
        zscan_param_layout.addWidget(self.zscan_gf_range, 1, 2)
        zscan_param_layout.addWidget(self.zscan_step, 1, 3)
        self.zscan_range.setToolTip("BO half-range, rounded to the nearest Step.")
        self.zscan_step.setToolTip("Z scan grid spacing for both BO and GF.")

        corrector_cfg_group = QGroupBox("Corrector Range / Origin")
        layout.addWidget(corrector_cfg_group)
        corrector_cfg_group.hide()
        corrector_cfg_layout = QGridLayout(corrector_cfg_group)
        corrector_cfg_layout.setContentsMargins(14, 12, 14, 12)
        corrector_cfg_layout.setHorizontalSpacing(10)
        corrector_cfg_layout.setVerticalSpacing(8)
        self.origin_boxes: Dict[str, QDoubleSpinBox] = {}
        self.lower_bound_boxes: Dict[str, QDoubleSpinBox] = {}
        self.upper_bound_boxes: Dict[str, QDoubleSpinBox] = {}
        header_style = "font-weight: 600; color: #37414b;"
        corrector_cfg_layout.addWidget(QLabel("Knob"), 0, 0)
        hdr_origin = QLabel("Origin")
        hdr_min = QLabel("Min")
        hdr_max = QLabel("Max")
        hdr_origin.setStyleSheet(header_style)
        hdr_min.setStyleSheet(header_style)
        hdr_max.setStyleSheet(header_style)
        corrector_cfg_layout.addWidget(hdr_origin, 0, 1)
        corrector_cfg_layout.addWidget(hdr_min, 0, 2)
        corrector_cfg_layout.addWidget(hdr_max, 0, 3)

        for row_idx, name in enumerate(CORRECTOR_KNOBS, start=1):
            name_lbl = QLabel(name)
            name_lbl.setStyleSheet("font-weight: 500;")
            corrector_cfg_layout.addWidget(name_lbl, row_idx, 0)

            origin_box = QDoubleSpinBox()
            origin_box.setRange(-1000.0, 1000.0)
            origin_box.setDecimals(3)
            origin_box.setSingleStep(0.01)
            origin_box.setValue(DEFAULT_ORIGINS[name])
            origin_box.setMaximumWidth(120)
            self.origin_boxes[name] = origin_box
            corrector_cfg_layout.addWidget(origin_box, row_idx, 1)

            lo_box = QDoubleSpinBox()
            lo_box.setRange(-1000.0, 1000.0)
            lo_box.setDecimals(3)
            lo_box.setSingleStep(0.01)
            lo_box.setValue(DEFAULT_BOUNDS[name][0])
            lo_box.setMaximumWidth(120)
            self.lower_bound_boxes[name] = lo_box
            corrector_cfg_layout.addWidget(lo_box, row_idx, 2)

            hi_box = QDoubleSpinBox()
            hi_box.setRange(-1000.0, 1000.0)
            hi_box.setDecimals(3)
            hi_box.setSingleStep(0.01)
            hi_box.setValue(DEFAULT_BOUNDS[name][1])
            hi_box.setMaximumWidth(120)
            self.upper_bound_boxes[name] = hi_box
            corrector_cfg_layout.addWidget(hi_box, row_idx, 3)
        corrector_cfg_layout.setColumnStretch(4, 1)

        stop_group = QGroupBox("Stop Summary")
        layout.addWidget(stop_group)
        stop_group.hide()
        stop_layout = QVBoxLayout(stop_group)
        stop_layout.setContentsMargins(14, 12, 14, 12)
        self.stop_summary_lbl = QLabel("")
        self.stop_summary_lbl.setWordWrap(True)
        self.stop_summary_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        stop_layout.addWidget(self.stop_summary_lbl)

        cfg_row = QHBoxLayout()
        self.save_cfg_btn = QPushButton("Save config")
        self.load_cfg_btn = QPushButton("Load config")
        cfg_row.addWidget(self.save_cfg_btn)
        cfg_row.addWidget(self.load_cfg_btn)
        self.save_cfg_btn.hide()
        self.load_cfg_btn.hide()
        cfg_row.addStretch(1)
        layout.addLayout(cfg_row)
        layout.addStretch(1)

    def _connect_signals(self):
        self.linear_preset_btn.clicked.connect(lambda: self._apply_knob_preset(LINEAR_KNOBS))
        self.nonlinear_preset_btn.clicked.connect(lambda: self._apply_knob_preset(NONLINEAR_KNOBS))
        self.corrector_preset_btn.clicked.connect(lambda: self._apply_knob_preset(CORRECTOR_KNOBS))
        self.zay_preset_btn.clicked.connect(self._apply_zay_preset)
        for box in self.knob_checks.values():
            box.toggled.connect(self._on_knob_selection_changed)

        self.method_box.currentTextChanged.connect(self._update_method_visibility)
        self.method_box.currentTextChanged.connect(self._update_stop_summary)
        self.method_box.currentTextChanged.connect(self._sync_main_method_box)
        self.main_method_box.currentTextChanged.connect(self._sync_config_method_box)
        self.n_init.valueChanged.connect(self._update_bo_budget)
        self.bo_max_steps.valueChanged.connect(self._update_bo_budget)
        self.bo_defaults_btn.clicked.connect(self._reset_bo_budget)
        self.gf_axis_max_steps.valueChanged.connect(self._update_stop_summary)
        self.stop_sigma_ratio.valueChanged.connect(self._update_stop_summary)
        self.stop_modulation.valueChanged.connect(self._update_stop_summary)
        self.stop_modulation_enabled.toggled.connect(self.stop_modulation.setEnabled)
        self.stop_modulation_enabled.toggled.connect(self._update_stop_summary)
        self.ei_stop_enabled.toggled.connect(self._update_stop_summary)
        self.ei_stop_mode_box.currentTextChanged.connect(self._apply_ei_stop_preset)
        self.ei_stop_threshold.valueChanged.connect(self._sync_ei_stop_preset)
        self.ei_stop_patience.valueChanged.connect(self._sync_ei_stop_preset)
        self.ei_stop_enabled.toggled.connect(self.ei_stop_values_row.setEnabled)

        self.sigma_mode_box.currentTextChanged.connect(self._apply_sigma_mode)
        self.sigma_mode_box.currentTextChanged.connect(self._sync_main_sigma_mode_box)
        self.main_sigma_mode_box.currentTextChanged.connect(self._sync_config_sigma_mode_box)
        self.zscan_method_bo.toggled.connect(self._on_zscan_method_changed)
        self.zscan_method_gf.toggled.connect(self._on_zscan_method_changed)
        self.bounds_sigma_mult.valueChanged.connect(self._refresh_zscan_status_label)
        self.zscan_sigma_box.valueChanged.connect(self._refresh_zscan_status_label)
        self.zscan_range.valueChanged.connect(self._refresh_zscan_status_label)
        self.zscan_step.valueChanged.connect(self._refresh_zscan_status_label)
        self.output_dir_browse_btn.clicked.connect(self._browse_output_dir)
        self.resume_file_browse_btn.clicked.connect(self._browse_resume_file)
        self.resume_file_clear_btn.clicked.connect(lambda: self.resume_file_edit.clear())
        self.resume_file_edit.editingFinished.connect(self._refresh_zscan_status_label)
        self.resume_file_clear_btn.clicked.connect(self._refresh_zscan_status_label)
        self.run_btn.clicked.connect(self._on_run)
        self.extend_bo_btn.clicked.connect(self._on_extend_bo)
        self.stop_btn.clicked.connect(self._on_stop)
        self.reset_initial_btn.clicked.connect(self._on_reset_to_initial)
        self.save_cfg_btn.clicked.connect(self._on_save_config)
        self.load_cfg_btn.clicked.connect(self._on_load_config)

    def _selected_params(self) -> List[str]:
        return [name for name in KNOB_ORDER if name not in CORRECTOR_KNOBS and self.knob_checks[name].isChecked()]

    def _apply_knob_preset(self, knob_names: List[str]):
        max_knobs = len(KNOB_ORDER)
        selected = set(knob_names[:max_knobs]) - set(CORRECTOR_KNOBS)
        for name, box in self.knob_checks.items():
            box.blockSignals(True)
            box.setChecked(name in selected)
            box.blockSignals(False)
        self._on_knob_selection_changed()

    def _apply_zay_preset(self):
        self._apply_knob_preset(["Ay"] + ZSCAN_KNOBS)

    def _on_knob_selection_changed(self):
        params = self._selected_params()
        # Z and Ay has a dedicated initial design. Keep it separate from
        # ordinary 2D scans, even when the axes are selected by hand.
        key = "Z and Ay (2D)" if set(params) == {"Ay", "Z scan knob"} else f"{len(params)}D"
        if key != self._bo_budget_key:
            if self._bo_budget_key:
                self._bo_budgets[self._bo_budget_key] = (self.n_init.value(), self.bo_max_steps.value())
            self._bo_budget_key = key
            self._set_bo_budget(*self._bo_budgets.get(key, default_bo_budget(params)))
        self.bo_budget_group.setTitle(f"BO steps — {key}")
        self.bo_budget_group.setEnabled(bool(params))
        self._refresh_selected_knobs_label()

    def _reset_bo_budget(self):
        self._set_bo_budget(*default_bo_budget(self._selected_params()))

    def _set_bo_budget(self, initial, total):
        # Preserve the total cap in older files even if it truncated initialization.
        self.n_init.setValue(min(initial, total))
        self.bo_max_steps.setValue(total)
        self._update_bo_budget()

    def _update_bo_budget(self):
        initial = self.n_init.value()
        self.bo_max_steps.setMinimum(initial)
        extra = self.bo_max_steps.value() - initial
        self.bo_budget_hint.setText(
            f"Total includes {initial} initial points and up to {extra} further BO steps. "
            "Resumed points count toward the total."
        )
        self._update_stop_summary()

    def _refresh_selected_knobs_label(self):
        params = self._selected_params()
        if params:
            self.selected_knobs_lbl.setText(f"Selected ({len(params)}/{len(KNOB_ORDER)}): {', '.join(params)}")
        else:
            self.selected_knobs_lbl.setText(f"Selected (0/{len(KNOB_ORDER)}): none")

    def _fmt_knob_value(self, value: Any) -> str:
        try:
            v = float(value)
        except Exception:
            return "-"
        if not np.isfinite(v):
            return "-"
        return f"{v:+.4f}"

    def _set_run_knob_state_params(self, channels: List[str]) -> None:
        if not hasattr(self, "knob_state_table"):
            return
        table = self.knob_state_table
        table.setRowCount(len(channels))
        for row, name in enumerate(channels):
            item_name = QTableWidgetItem(str(name))
            table.setItem(row, 0, item_name)
            for col in (1, 2):
                table.setItem(row, col, QTableWidgetItem("-"))

    def _compute_machine_values_for_display(self, knob_values: Dict[str, float]) -> Dict[str, float]:
        ctrl = self._run_controller
        fn = getattr(ctrl, "compute_machine_setpoint_values", None) if ctrl is not None else None
        if callable(fn):
            try:
                out = fn(dict(knob_values), knob_names=list(self._run_selected_knobs))
                return {str(k): float(v) for k, v in dict(out or {}).items()}
            except Exception:
                pass
        # Fallback: keep knob-level display.
        out: Dict[str, float] = {}
        for p in self._run_selected_knobs:
            out[f"knob:{p}"] = float(knob_values.get(p, self._run_initial_values.get(f"knob:{p}", float("nan"))))
        return out

    def _update_run_knob_state_table(self) -> None:
        if not hasattr(self, "knob_state_table"):
            return
        params = list(self._run_state_channels or [])
        table = self.knob_state_table
        if table.rowCount() != len(params):
            self._set_run_knob_state_params(params)
        for row, name in enumerate(params):
            init_txt = self._fmt_knob_value(self._run_initial_values.get(name, float("nan")))
            cur_txt = self._fmt_knob_value(self._run_current_values.get(name, float("nan")))
            table.setItem(row, 0, QTableWidgetItem(str(name)))
            table.setItem(row, 1, QTableWidgetItem(init_txt))
            table.setItem(row, 2, QTableWidgetItem(cur_txt))

    def _axis_from_chosen_by(self, chosen_by: str) -> str:
        text = str(chosen_by or "")
        if not text.startswith("GF["):
            return ""
        end = text.find("]")
        if end <= 3:
            return ""
        return text[3:end]

    def _on_scan_blink_timer(self):
        if not self._active_scan_knobs:
            return
        self._scan_blink_on = not self._scan_blink_on
        active_set = set(self._active_scan_knobs)
        for name, box in self.knob_checks.items():
            if name in active_set:
                box.setProperty("scanBlink", self._scan_blink_on)
                box.style().unpolish(box)
                box.style().polish(box)
                box.update()

    def _refresh_knob_state_labels(self) -> None:
        active_set = set(self._active_scan_knobs)
        done_set = set(self._done_scan_knobs)
        # Show WAITING immediately after START (thread startup can lag before isRunning() becomes True).
        running_now = bool(self.worker is not None)
        selected_set = set(self._run_selected_knobs if self._run_selected_knobs else self._selected_params())
        for name, box in self.knob_checks.items():
            is_active = name in active_set
            # Active state takes precedence over DONE style.
            is_done = (name in done_set) and (not is_active)
            box.setProperty("scanDone", is_done)
            is_waiting = bool(running_now and (name in selected_set) and (not is_active) and (not is_done))
            box.setProperty("scanWaiting", is_waiting)
            if is_active:
                tag = "RUNNING"
            elif is_done:
                tag = "DONE!"
            elif is_waiting:
                tag = "WAITING"
            else:
                tag = ""
            box.setText(f"{name}  {tag}" if tag else name)
            box.style().unpolish(box)
            box.style().polish(box)
            box.update()

    def _set_active_scan_knobs(self, knob_names: List[str]) -> None:
        keep = [name for name in KNOB_ORDER if name in set(knob_names) and name in self.knob_checks]
        self._active_scan_knobs = keep
        active_set = set(keep)
        if active_set:
            if not self._scan_blink_timer.isActive():
                self._scan_blink_timer.start()
        else:
            self._scan_blink_timer.stop()
            self._scan_blink_on = False
        for name, box in self.knob_checks.items():
            is_active = name in active_set
            box.setProperty("scanActive", is_active)
            box.setProperty("scanBlink", bool(is_active and self._scan_blink_on))
        self._refresh_knob_state_labels()

    def _set_done_scan_knobs(self, knob_names: List[str]) -> None:
        keep = [name for name in KNOB_ORDER if name in set(knob_names) and name in self.knob_checks]
        self._done_scan_knobs = keep
        done_set = set(keep)
        for name, box in self.knob_checks.items():
            box.setProperty("scanDone", name in done_set)
        self._refresh_knob_state_labels()

    def _set_form_row_visible(self, form: QFormLayout, field: QWidget, visible: bool) -> None:
        lab = form.labelForField(field)
        if lab is not None:
            lab.setVisible(visible)
        field.setVisible(visible)

    def _is_sequential_method(self, method: str) -> bool:
        return str(method).upper() in {"GF", "SEQUENTIAL"}

    def _get_zscan_method(self) -> str:
        return "GF" if self.zscan_method_gf.isChecked() else "BO"

    def _set_zscan_method(self, method: str) -> None:
        desired = "GF" if str(method).upper() == "GF" else "BO"
        self.zscan_method_bo.blockSignals(True)
        self.zscan_method_gf.blockSignals(True)
        self.zscan_method_bo.setChecked(desired == "BO")
        self.zscan_method_gf.setChecked(desired == "GF")
        self.zscan_method_bo.blockSignals(False)
        self.zscan_method_gf.blockSignals(False)

    def _on_zscan_method_changed(self) -> None:
        if self.method_box.currentText().upper() == "BO":
            self._set_zscan_method("BO")
        self._refresh_zscan_status_label()

    def _init_sigma_settings(self):
        self._sigma_fields = {name: box for name, box in self.sigma_boxes.items()
                              if name not in CORRECTOR_KNOBS}
        self._sigma_fields[sigma_store.Z_AXIS] = self.zscan_sigma_box
        self._sigma_limits = {name: (box.minimum(), box.maximum(), box.decimals())
                              for name, box in self._sigma_fields.items()}
        self._sigma_path = sigma_store.settings_path()
        self._displayed_sigmas = {}
        try:
            mode, self._sigma_overrides = sigma_store.read_settings(self._sigma_path, self._sigma_limits)
        except (OSError, ValueError) as exc:
            mode, self._sigma_overrides = "30", {}
            self.sigma_note.setText(f"Using factory presets. Could not load saved σ — {exc}")
        else:
            self.sigma_note.setText("Edits are saved for this mode. GF updates can change all three modes.")
        self.sigma_note.setToolTip(str(self._sigma_path))
        self.sigma_mode_box.setCurrentText(mode)
        self._apply_sigma_mode(mode)
        for name, box in self._sigma_fields.items():
            box.setKeyboardTracking(False)
            box.editingFinished.connect(lambda axis=name: self._commit_sigma_edit(axis))
        for combo in (self.main_sigma_mode_box, self.sigma_mode_box):
            combo.textActivated.connect(lambda _: self._save_sigmas(self._sigma_overrides))

    def _save_sigmas(self, updated):
        mode = self.sigma_mode_box.currentText()
        try:
            sigma_store.write_settings(self._sigma_path, mode, updated)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Could not save sigma settings", str(exc))
            return False
        self._sigma_overrides = updated
        self.sigma_note.setText("Sigma settings saved. Manual edits apply to the selected mode.")
        return True

    def _commit_sigma_edit(self, name):
        value = self._sigma_fields[name].value()
        if value == self._displayed_sigmas[name]:
            return
        mode = self.sigma_mode_box.currentText()
        updated = dict(self._sigma_overrides)
        updated[mode] = {**updated.get(mode, {}), name: value}
        if self._save_sigmas(updated):
            self._displayed_sigmas[name] = value
        else:
            self._show_sigma(name, self._displayed_sigmas[name])

    def _show_sigma(self, name, value):
        box = self._sigma_fields[name]
        box.setValue(value)
        self._displayed_sigmas[name] = box.value()

    def _apply_sigma_mode(self, mode: str):
        overrides = self._sigma_overrides.get(mode, {})
        for name in self._sigma_fields:
            self._show_sigma(name, overrides.get(name, sigma_for_mode(mode, name)))
        for name in CORRECTOR_KNOBS:
            self.sigma_boxes[name].setValue(sigma_for_mode(mode, name))

    def _reset_sigmas(self):
        answer = QMessageBox.question(
            self, "Reset sigma presets",
            "Restore factory sigma values for all axes in all three modes?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel)
        if answer == QMessageBox.StandardButton.Yes and self._save_sigmas({}):
            self._apply_sigma_mode(self.sigma_mode_box.currentText())
            self.sigma_note.setText("Factory sigma values restored for all modes.")

    def _update_sigma_from_gf(self):
        mode = self.sigma_mode_box.currentText()
        base = Path(self.output_dir_edit.text().strip() or default_output_base_dir()).expanduser()
        run = sigma_store.latest_gf_run(base, self._sigma_fields, mode)
        while True:
            if run is None:
                selected = QFileDialog.getExistingDirectory(self, "Select a saved GF run folder", str(base))
                if not selected:
                    return
                try:
                    folder = Path(selected)
                    run = folder, *sigma_store.read_gf_run(folder, self._sigma_fields)
                except (OSError, ValueError) as exc:
                    QMessageBox.warning(self, "Cannot load GF fit", str(exc))
                    return
            folder, source, fits = run
            dialog = GFSigmaDialog(self, folder, source, fits, self._sigma_limits)
            result = dialog.exec()
            chosen = dialog.selected()
            dialog.deleteLater()
            if result == GFSigmaDialog.CHOOSE_RUN:
                run = None
                continue
            if result != QDialog.DialogCode.Accepted or not chosen:
                return
            updated = {key: dict(row) for key, row in self._sigma_overrides.items()}
            for axis, values in chosen.items():
                for target, value in values.items():
                    updated.setdefault(target, {})[axis] = value
            if self._save_sigmas(updated):
                for axis in chosen:
                    self._show_sigma(axis, updated[mode][axis])
                self.sigma_note.setText(f"Saved σ for {', '.join(chosen)} across all modes from {folder.name} ({source}°).")
            return

    def _browse_output_dir(self):
        current = self.output_dir_edit.text().strip() or str(default_output_base_dir())
        path = QFileDialog.getExistingDirectory(self, "Select save directory", current)
        if path:
            self.output_dir_edit.setText(path)

    def _sync_main_method_box(self, method: str):
        self.main_method_box.blockSignals(True)
        self.main_method_box.setCurrentText(method)
        self.main_method_box.blockSignals(False)

    def _sync_config_method_box(self, method: str):
        self.method_box.blockSignals(True)
        self.method_box.setCurrentText(method)
        self.method_box.blockSignals(False)
        self._update_method_visibility()
        self._update_stop_summary()

    def _sync_main_sigma_mode_box(self, mode: str):
        self.main_sigma_mode_box.blockSignals(True)
        self.main_sigma_mode_box.setCurrentText(mode)
        self.main_sigma_mode_box.blockSignals(False)
        self._refresh_zscan_status_label()

    def _sync_config_sigma_mode_box(self, mode: str):
        self.sigma_mode_box.blockSignals(True)
        self.sigma_mode_box.setCurrentText(mode)
        self.sigma_mode_box.blockSignals(False)
        self._apply_sigma_mode(mode)
        self._refresh_zscan_status_label()

    def _zscan_preview_position(self, mode):
        resume = self.resume_file_edit.text().strip()
        if resume:
            origin = self._load_resume_origin_state(Path(resume).expanduser()) or {}
            if str(origin.get("scan_mode_label", mode)) != mode:
                raise ValueError("Resume mirror and scan mode disagree.")
            return float(origin.get("zscan_base_values", {}).get("Z scan knob", np.nan))
        return float(self.interface.get_zscan_status(scan_mode_label=mode)["position"])

    def _refresh_zscan_status_label(self):
        if not hasattr(self, "zscan_status_lbl"):
            return
        mode = str(self.main_sigma_mode_box.currentText() or self.sigma_mode_box.currentText() or "30")

        locked = (
            self._zscan_display_lock
            if (self.worker is not None and self.worker.isRunning() and isinstance(self._zscan_display_lock, dict))
            else None
        )
        if locked is not None:
            axis_name = str(locked.get("axis", "M30LY"))
            pos = float(locked.get("position", float("nan")))
        else:
            axis_name = {"2-8": "M8LY", "30": "M30LY", "174": "M174LY"}.get(mode, "M30LY")
            try:
                pos = self._zscan_preview_position(mode)
            except Exception:
                pos = float("nan")

        sigma = float(self.zscan_sigma_box.value()) if hasattr(self, "zscan_sigma_box") else float(DEFAULT_SIGMAS["Z scan knob"])
        rng = float(self.zscan_range.value()) if hasattr(self, "zscan_range") else float(ZSCAN_DEFAULT_RANGE)
        step = float(self.zscan_step.value()) if hasattr(self, "zscan_step") else float(ZSCAN_DEFAULT_STEP)
        z_method = "BO" if self.method_box.currentText().upper() == "BO" else self._get_zscan_method()
        span = self.bounds_sigma_mult.value() * sigma if z_method == "GF" else rng
        rng = round(span / step) * step
        # The worker may have expanded the scan bounds after a failed fit.
        active_cfg = self.last_run_cfg if locked is not None else None
        if active_cfg is not None and "Z scan knob" in active_cfg.params:
            z_method = "BO" if active_cfg.method.upper() == "BO" else active_cfg.zscan_method
            step = active_cfg.param_steps.get("Z scan knob", active_cfg.zscan_step)
            sigma = active_cfg.init_sigma["Z scan knob"]
            pos = active_cfg.param_origins["Z scan knob"]
            lo, hi = active_cfg.bounds["Z scan knob"]
            rng = (hi - lo) / 2
        gf = z_method == "GF"
        self.zscan_range_title.setText("Initial range" if gf else "Half-width (mm)")
        self.zscan_range.setVisible(not gf)
        self.zscan_range.setEnabled(not gf)
        self.zscan_gf_range.setVisible(gf)
        self.zscan_sigma_box.setEnabled(gf)
        self.zscan_gf_range.setText(f"±{self.bounds_sigma_mult.value():g}σ")
        if np.isfinite(pos):
            center_label = "Start" if locked is not None or self.resume_file_edit.text().strip() else "Position"
            details = f"{center_label}: {pos:.6f} mm  Range: {pos-rng:.6f} – {pos+rng:.6f} mm"
        else:
            details = "Position: n/a  Range: n/a"
        self.zscan_status_lbl.setToolTip(f"Step-rounded range: ±{rng:.4f} mm")
        self.zscan_status_lbl.setText(f"{axis_name}  {z_method}  {details}  Step: {step:.4f} mm")

    def _find_resume_origin_file(self, csv_path: Path) -> Optional[Path]:
        parent = csv_path.resolve().parent
        direct = parent / "machine_origin.json"
        if direct.exists():
            return direct
        tagged = sorted(parent.glob("machine_origin-*.json"))
        return tagged[-1] if tagged else None

    def _load_resume_origin_state(self, csv_path: Path) -> Optional[Dict[str, Any]]:
        origin_path = self._find_resume_origin_file(csv_path)
        if origin_path is None:
            return None
        with open(origin_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _browse_resume_file(self):
        current_base = self.output_dir_edit.text().strip() or str(default_output_base_dir())
        current = self.resume_file_edit.text().strip() or str(Path(current_base).expanduser().resolve())
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select interrupted measurements.csv",
            current,
            "CSV (*.csv);;All files (*)",
        )
        if not path:
            return
        self.resume_file_edit.setText(path)
        cfg_path = Path(path).resolve().parent / "config.json"
        if cfg_path.exists():
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                self._set_config_to_ui(payload)
                self._set_status(f"Status: resume file loaded with config -> {path}", state="info")
                self._append_log(f"Loaded resume config from {cfg_path}")
            except Exception as e:
                self._set_status(f"Status: resume file selected -> {path}", state="info")
                self._append_log(f"Resume config load failed: {e}")
        else:
            self._set_status(f"Status: resume file selected -> {path}", state="info")
        origin_path = self._find_resume_origin_file(Path(path))
        if origin_path is not None:
            try:
                self.current_machine_origin = self._load_resume_origin_state(Path(path))
            except Exception:
                self.current_machine_origin = None
            self._append_log(f"Resume origin found: {origin_path}")
        else:
            self.current_machine_origin = None
        self._refresh_zscan_status_label()

    def _load_warm_start_rows(self, csv_path: Path, *, strict=False) -> List[Dict]:
        rows_out: List[Dict] = []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header:
                raise ValueError("Resume CSV is empty.")
            if "modulation" not in header or "mod_err" not in header:
                raise ValueError("Resume CSV does not look like measurements.csv.")

            mod_idx = header.index("modulation")
            mod_err_idx = header.index("mod_err")
            param_names = header[2:mod_idx]
            dat_col_to_key = {
                "dat_modulation": "modulation",
                "dat_error": "error",
                "dat_beamsize": "beamsize",
                "dat_ebeamsize": "ebeamsize",
                "dat_average": "average",
                "dat_phase": "phase",
                "dat_filename": "filename",
                "dat_ict_average": "ict_average",
            }
            dat_indices = {col: header.index(col) for col in DAT_CSV_COLUMNS if col in header}
            chosen_by_idx = header.index("chosen_by") if "chosen_by" in header else None

            for row in reader:
                if strict and row and len(row) != len(header):
                    raise ValueError(f"Incomplete measurement at CSV line {reader.line_num}.")
                if not row or len(row) <= mod_err_idx:
                    continue
                x = {name: float(row[2 + i]) for i, name in enumerate(param_names)}
                dat = {}
                for col_name, idx in dat_indices.items():
                    raw = row[idx]
                    key = dat_col_to_key[col_name]
                    if key == "filename":
                        dat[key] = raw
                    else:
                        try:
                            dat[key] = float(raw)
                        except Exception:
                            dat[key] = float("nan")
                rows_out.append({
                    "step": int(row[0]),
                    "t_iso": str(row[1]),
                    "x": x,
                    "y": float(row[mod_idx]),
                    "y_err": float(row[mod_err_idx]),
                    "chosen_by": str(row[chosen_by_idx]) if chosen_by_idx is not None and chosen_by_idx < len(row) else "warm_start",
                    "dat": dat,
                })
        return rows_out

    def _split_resume_rows_for_remeasure(self, rows: List[Dict]) -> tuple[List[Dict], List[Dict]]:
        if not rows:
            return [], []
        if str(rows[-1].get("chosen_by", "")).startswith("SET["):
            return list(rows), []  # A completed selection has no pending measurement.
        return list(rows[:-1]), [dict(rows[-1])]

    def _update_method_visibility(self):
        method = self.method_box.currentText().upper()
        is_gf = self._is_sequential_method(method)
        is_bo = (method == "BO")
        self._set_form_row_visible(self.cfg_form, self.bounds_sigma_mult, False)
        self._set_form_row_visible(self.cfg_form, self.gf_axis_max_steps, is_gf)
        self._set_form_row_visible(self.cfg_form, self.stop_sigma_ratio, is_gf)
        self.bo_budget_group.setVisible(is_bo)
        self._set_form_row_visible(self.cfg_form, self.ucb_beta, False)
        self._set_form_row_visible(self.cfg_form, self.acq_box, is_bo)
        self._set_form_row_visible(self.cfg_form, self.kernel_box, False)
        self._set_form_row_visible(self.cfg_form, self.ei_xi, False)
        self._set_form_row_visible(self.cfg_form, self.gp_sig, False)
        self._set_form_row_visible(self.cfg_form, self.gp_noise, False)
        self._set_form_row_visible(self.cfg_form, self.stop_mod_row, False)
        self._set_form_row_visible(self.cfg_form, self.ei_stop_hint_lbl, is_bo)
        self._set_form_row_visible(self.cfg_form, self.ei_stop_row, is_bo)
        self._set_form_row_visible(self.cfg_form, self.ei_stop_values_row, is_bo)
        if is_bo:
            self._set_zscan_method("BO")
        zscan_method_enabled = is_gf
        self.zscan_method_lbl.setEnabled(zscan_method_enabled)
        self.zscan_method_bo.setEnabled(zscan_method_enabled)
        self.zscan_method_gf.setEnabled(zscan_method_enabled)
        self._refresh_zscan_status_label()
        self.main_view_stack.setCurrentIndex(1 if (is_gf or self._should_show_bo_corrector_heatmap()) else 0)

    def _apply_ei_stop_preset(self, mode):
        if mode in EI_STOP_MODES:
            threshold, patience = EI_STOP_MODES[mode]
            for widget, value in ((self.ei_stop_threshold, threshold), (self.ei_stop_patience, patience)):
                widget.blockSignals(True)
                widget.setValue(value)
                widget.blockSignals(False)
        self._update_stop_summary()

    def _sync_ei_stop_preset(self):
        pair = (self.ei_stop_threshold.value(), self.ei_stop_patience.value())
        mode = next((name for name, values in EI_STOP_MODES.items() if pair == values), "Custom")
        self.ei_stop_mode_box.blockSignals(True)
        self.ei_stop_mode_box.setCurrentText(mode)
        self.ei_stop_mode_box.blockSignals(False)
        self._update_stop_summary()

    def _update_stop_summary(self):
        method = self.method_box.currentText().upper()
        if self._is_sequential_method(method):
            txt = (
                "Sequential axis stop rule:\n"
                f"- each selected axis gets at least 3 points\n"
                f"- stop axis when mu_std <= sigma_fit x {float(self.stop_sigma_ratio.value()):.4g}\n"
                f"- or axis measured points >= {int(self.gf_axis_max_steps.value())} (init0/init+/init- already count as 3)"
            )
        else:
            ei_stop_line = ""
            if method == "BO":
                if self.ei_stop_enabled.isChecked():
                    thr, patience = self.ei_stop_threshold.value(), self.ei_stop_patience.value()
                    ei_stop_line = (
                        f"- or EI stop mode {self.ei_stop_mode_box.currentText()} "
                        f"(EI max <= {thr:.4g} for {patience} consecutive checks)\n"
                    )
                else:
                    ei_stop_line = "- EI-based stop disabled\n"
            txt = (
                "BO stop rule:\n"
                f"- total steps >= {int(self.bo_max_steps.value())} (including initial / resumed points)\n"
                f"- or operator / average warning stop\n"
                f"{ei_stop_line}"
            )
        self.stop_summary_lbl.setText(txt)

    def _collect_config(self, *, defer_z=False) -> OptimizerConfig:
        params = self._selected_params()
        if not params:
            raise ValueError("Select at least one knob.")

        zscan_sigma_val = float(self.zscan_sigma_box.value())
        zscan_range_val = float(self.zscan_range.value())
        zscan_step_val = float(self.zscan_step.value())
        if zscan_sigma_val <= 0.0:
            raise ValueError("Z scan sigma must be positive.")
        if zscan_range_val <= 0.0:
            raise ValueError("Z scan range must be positive.")
        if zscan_step_val <= 0.0:
            raise ValueError("Z scan step must be positive.")

        sigma_map = {}
        top_method = self.method_box.currentText().upper()
        zscan_scan_method = "BO" if top_method == "BO" else self._get_zscan_method()
        for p in params:
            if p in self.sigma_boxes:
                sigma_map[p] = float(self.sigma_boxes[p].value())
            elif p in ZSCAN_KNOBS:
                if zscan_scan_method == "GF":
                    sigma_map[p] = float(zscan_sigma_val)
                else:
                    sigma_map[p] = max(zscan_step_val, 0.5 * zscan_range_val)
            else:
                sigma_map[p] = float(DEFAULT_SIGMAS.get(p, 0.5))
        knob_step = float(self.knob_step.value())
        half_range_mult = float(self.bounds_sigma_mult.value())
        origin_map = {}
        bounds = {}
        param_steps = {}
        for p in params:
            axis_step = float(zscan_step_val if p in ZSCAN_KNOBS else knob_step)
            param_steps[p] = axis_step
            if p in CORRECTOR_KNOBS:
                origin_map[p] = float(self.origin_boxes[p].value())
                lo = round(float(self.lower_bound_boxes[p].value()) / axis_step) * axis_step
                hi = round(float(self.upper_bound_boxes[p].value()) / axis_step) * axis_step
            elif p in ZSCAN_KNOBS:
                origin_map[p] = float(DEFAULT_ORIGINS.get(p, 0.0))
                if zscan_scan_method == "BO":
                    lo = round((-zscan_range_val) / axis_step) * axis_step
                    hi = round((+zscan_range_val) / axis_step) * axis_step
                else:
                    span = half_range_mult * sigma_map[p]
                    lo = round((-span) / axis_step) * axis_step
                    hi = round((+span) / axis_step) * axis_step
            else:
                origin_map[p] = float(DEFAULT_ORIGINS.get(p, 0.0))
                span = half_range_mult * sigma_map[p]
                lo = round((-span) / axis_step) * axis_step
                hi = round((+span) / axis_step) * axis_step
            if lo >= hi:
                raise ValueError(f"Invalid range for {p}: min must be smaller than max.")
            if not (lo <= origin_map[p] <= hi):
                raise ValueError(f"Origin for {p} must be inside its configured range.")
            bounds[p] = (float(lo), float(hi))

        mode_name = "linear" if all(p in LINEAR_KNOBS for p in params) else "custom"

        cfg = OptimizerConfig(
            mode_name=mode_name,
            method=self.method_box.currentText(),
            acquisition=self.acq_box.currentText(),
            params=params,
            bounds=bounds,
            init_sigma=sigma_map,
            param_origins=origin_map,
            scan_mode_label=self.sigma_mode_box.currentText(),
            meas_sigma=0.01,
            expected_y_max=None,
            stop_modulation=None,
            knob_step=knob_step,
            param_steps=param_steps,
            zscan_axis_names=list(ZSCAN_KNOBS),
            zscan_method=zscan_scan_method,
            zscan_range=float(zscan_range_val),
            zscan_step=float(zscan_step_val),
            max_steps=int(self.bo_max_steps.value()),
            bo_max_steps=int(self.bo_max_steps.value()),
            gf_axis_max_steps=int(self.gf_axis_max_steps.value()),
            gf_axis_min_points=3,
            stop_sigma_ratio=float(self.stop_sigma_ratio.value()),
            n_init_random=int(self.n_init.value()),
            n_candidates=int(recommended_candidate_pool(len(params))),
            gp_kernel=self.kernel_box.currentText(),
            gp_length_scale=1.0,
            gp_ard_length_scales=sigma_map,
            hyperparameter_mode=self.hyperparameter_mode_box.currentText(),
            zscan_kernel=self.zscan_kernel_box.currentText(),
            zscan_initial_points=int(self.zscan_initial_points_box.value()),
            length_scale_n_step_floor=2.0,
            hyperparameter_preset_version="BO2026-conservative-v1",
            gp_signal_var=float(self.gp_sig.value()),
            gp_noise_var=float(self.gp_noise.value()),
            ucb_beta=float(self.ucb_beta.value()),
            ei_xi=float(self.ei_xi.value()),
            bo_stop_on_low_acq=bool(self.ei_stop_enabled.isChecked()),
            bo_low_acq_threshold=float(self.ei_stop_threshold.value()),
            bo_low_acq_patience=int(self.ei_stop_patience.value()),
            average_pause_ratio=float(self.avg_pause_ratio.value()),
        )

        # Save/preview uses the current position. START binds the actual snapshot
        # once it knows whether this is a fresh run or a resume.
        if not defer_z and "Z scan knob" in params:
            pos = self._zscan_preview_position(cfg.scan_mode_label)
            _IPBSM_OPT.bind_zscan_origin(cfg, {"zscan_base_values": {"Z scan knob": pos}})
        return cfg

    def _set_config_to_ui(self, cfg: dict):
        params = cfg.get("params", LINEAR_KNOBS)
        self._apply_knob_preset(params)

        method_name = str(cfg.get("method", "BO") or "BO")
        if method_name.upper() == "GF":
            method_name = "Sequential"
        elif method_name.upper() in {"TRBO", "LQO", "LQF"}:
            method_name = "BO"
        self.method_box.setCurrentText(method_name)
        self.kernel_box.setCurrentText(cfg.get("gp_kernel", "rbf"))
        self.acq_box.setCurrentText(cfg.get("acquisition", "EI"))
        # Pre-BO2026 config files do not have this key and must retain their
        # previous init_sigma-derived ARD behavior.
        self.hyperparameter_mode_box.setCurrentText(cfg.get("hyperparameter_mode", "legacy_fixed"))
        self.zscan_kernel_box.setCurrentText(cfg.get("zscan_kernel", "rbf"))
        self.zscan_initial_points_box.setValue(int(cfg.get("zscan_initial_points", 3)))

        # Changing modes loads presets. Restore the saved sigmas afterwards so
        # a custom Ay/Z run resumes on the same mirror and with the same bounds.
        if "scan_mode_label" in cfg:
            self.sigma_mode_box.setCurrentText(str(cfg["scan_mode_label"]))
        init_sigma = cfg.get("init_sigma", {})
        param_origins = cfg.get("param_origins", {})
        bounds = cfg.get("bounds", {})
        mode = self.sigma_mode_box.currentText()
        self._apply_sigma_mode(mode)
        for name, value in init_sigma.items():
            if name in self._sigma_fields:
                self._show_sigma(name, float(value))
            elif name in CORRECTOR_KNOBS:
                self.sigma_boxes[name].setValue(float(value))
        if "zscan_sigma" in cfg:
            self._show_sigma(sigma_store.Z_AXIS, float(cfg["zscan_sigma"]))
        self._set_zscan_method(str(cfg.get("zscan_method", "BO")))
        self.zscan_range.setValue(float(cfg.get("zscan_range", ZSCAN_DEFAULT_RANGE)))
        z_step = (cfg.get("param_steps") or {}).get("Z scan knob", cfg.get("zscan_step", ZSCAN_DEFAULT_STEP))
        self.zscan_step.setValue(float(z_step))
        for name in CORRECTOR_KNOBS:
            self.origin_boxes[name].setValue(float(param_origins.get(name, DEFAULT_ORIGINS[name])))
            bound_pair = bounds.get(name, DEFAULT_BOUNDS[name])
            self.lower_bound_boxes[name].setValue(float(bound_pair[0]))
            self.upper_bound_boxes[name].setValue(float(bound_pair[1]))
        save_dir = cfg.get("output_base_dir")
        if save_dir:
            self.output_dir_edit.setText(str(save_dir))

        if bounds and not param_origins:
            first_key = next(iter(bounds.keys()))
            lo, hi = bounds[first_key]
            sigma = max(float(init_sigma.get(first_key, DEFAULT_SIGMAS.get(first_key, 0.5))), 1e-9)
            mult = max(abs(float(lo)), abs(float(hi))) / sigma
            self.bounds_sigma_mult.setValue(mult)

        self.knob_step.setValue(float(cfg.get("knob_step", 0.01)))
        if method_name.upper() == "BO":
            initial, total = default_bo_budget(self._selected_params())
            self._set_bo_budget(int(cfg.get("n_init_random", initial)),
                                int(cfg.get("bo_max_steps", cfg.get("max_steps", total))))
        self.gf_axis_max_steps.setValue(int(cfg.get("gf_axis_max_steps", 7)))
        stop_mod = cfg.get("stop_modulation", None)
        self.stop_modulation_enabled.setChecked(stop_mod is not None)
        self.stop_modulation.setValue(float(0.75 if stop_mod is None else stop_mod))
        self.stop_sigma_ratio.setValue(float(cfg.get("stop_sigma_ratio", cfg.get("stop_mu_sigma", 0.20))))
        self.avg_pause_ratio.setValue(float(cfg.get("average_pause_ratio", 0.80)))
        self.ucb_beta.setValue(float(cfg.get("ucb_beta", 2.0)))
        self.ei_xi.setValue(float(cfg.get("ei_xi", 0.0)))
        self.gp_sig.setValue(float(cfg.get("gp_signal_var", 0.15)))
        self.gp_noise.setValue(float(cfg.get("gp_noise_var", 1e-4)))
        self.ei_stop_enabled.setChecked(bool(cfg.get("bo_stop_on_low_acq", True)))
        thr = float(cfg.get("bo_low_acq_threshold", 1e-4))
        patience = int(cfg.get("bo_low_acq_patience", 2))
        self.ei_stop_threshold.setValue(thr)
        self.ei_stop_patience.setValue(patience)
        self._sync_ei_stop_preset()

        self._on_knob_selection_changed()
        if "scan_mode_label" not in cfg:
            self._sync_sigma_mode_from_values()
        self._update_method_visibility()
        self._update_stop_summary()

    def _sync_sigma_mode_from_values(self):
        current_vals = {name: float(box.value()) for name, box in self.sigma_boxes.items()}
        matched = None
        for mode in SIGMA_MODE_FACTORS.keys():
            target = {name: self._sigma_overrides.get(mode, {}).get(name, sigma_for_mode(mode, name))
                      for name in SIGMA_KNOBS}
            if all(abs(current_vals[name] - target[name]) < 1e-9 for name in SIGMA_KNOBS):
                matched = mode
                break
        self.sigma_mode_box.blockSignals(True)
        self.sigma_mode_box.setCurrentText(matched or "30")
        self.sigma_mode_box.blockSignals(False)
        self._sync_main_sigma_mode_box(matched or "30")

    def _make_controller(self, cfg: OptimizerConfig, baseline_state: Optional[Dict[str, Any]] = None):
        return EPICSIPBSMController(
            interface=self.interface,
            mode_name=cfg.mode_name,
            scan_mode_label=cfg.scan_mode_label,
            baseline_state=baseline_state,
        )

    def _on_reset_to_initial(self):
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.warning(self, "Busy", "Stop the optimizer before resetting to the initial state.")
            return
        origin = self.current_machine_origin
        if not origin:
            resume_path_text = self.resume_file_edit.text().strip()
            if resume_path_text:
                try:
                    origin = self._load_resume_origin_state(Path(resume_path_text).expanduser().resolve())
                    self.current_machine_origin = origin
                except Exception as e:
                    QMessageBox.warning(self, "Reset failed", f"Could not load machine origin: {e}")
                    return
        if not origin:
            QMessageBox.information(
                self,
                "No Initial State",
                "No machine origin is loaded yet. Start a run or load a previous resume file first.",
            )
            return
        try:
            self.interface.restore_knob_origin(origin)
        except Exception as e:
            self._append_log(f"Reset to initial failed: {e}")
            QMessageBox.warning(self, "Reset failed", str(e))
            return
        lin_n = len(origin.get("linear_base_positions", {}) or {})
        cur_n = len(origin.get("nonlinear_base_currents", {}) or {})
        cor_n = len(origin.get("corrector_base_values", {}) or {})
        zscan_n = len(origin.get("zscan_base_values", {}) or {})
        self._set_status("Status: restored to initial machine state", state="success")
        self._append_log(
            f"Reset to initial completed: restored {lin_n} linear magnets, {cur_n} nonlinear current channels, "
            f"{cor_n} corrector channels, {zscan_n} z-scan channels"
        )

    def _append_log(self, line: str):
        self.log_box.appendPlainText(str(line))

    def _load_measurements_from_csv(self, csv_path: Path, cfg: OptimizerConfig):
        X, y, yerr, chosen_by, average = [], [], [], [], []
        if not csv_path.exists():
            return (
                np.zeros((0, len(cfg.params)), float),
                np.zeros((0,), float),
                np.zeros((0,), float),
                [],
                np.zeros((0,), float),
            )
        with open(csv_path, "r", encoding="utf-8") as f:
            r = csv.reader(f)
            header = next(r, None)
            if not header:
                return (
                    np.zeros((0, len(cfg.params)), float),
                    np.zeros((0,), float),
                    np.zeros((0,), float),
                    [],
                    np.zeros((0,), float),
                )
            if "modulation" not in header or "mod_err" not in header:
                return (
                    np.zeros((0, len(cfg.params)), float),
                    np.zeros((0,), float),
                    np.zeros((0,), float),
                    [],
                    np.zeros((0,), float),
                )
            mod_idx = header.index("modulation")
            mod_err_idx = header.index("mod_err")
            avg_idx = header.index("dat_average") if "dat_average" in header else None
            chosen_by_idx = header.index("chosen_by") if "chosen_by" in header else None
            csv_params = header[2:mod_idx]
            for row in r:
                if not row or len(row) <= mod_err_idx:
                    continue
                if chosen_by_idx is not None and chosen_by_idx < len(row) and row[chosen_by_idx].startswith("SET["):
                    continue
                x_map = {}
                for i, name in enumerate(csv_params):
                    col = 2 + i
                    if col < len(row):
                        try:
                            x_map[name] = float(row[col])
                        except Exception:
                            x_map[name] = float("nan")
                X.append([float(x_map.get(p, float("nan"))) for p in cfg.params])
                y.append(float(row[mod_idx]))
                yerr.append(float(row[mod_err_idx]))
                chosen_by.append(
                    str(row[chosen_by_idx])
                    if chosen_by_idx is not None and chosen_by_idx < len(row)
                    else ""
                )
                if avg_idx is not None and avg_idx < len(row):
                    try:
                        average.append(float(row[avg_idx]))
                    except Exception:
                        average.append(float("nan"))
                else:
                    average.append(float("nan"))
        return (
            np.array(X, float) if X else np.zeros((0, len(cfg.params)), float),
            np.array(y, float) if y else np.zeros((0,), float),
            np.array(yerr, float) if yerr else np.zeros((0,), float),
            chosen_by,
            np.array(average, float) if average else np.zeros((0,), float),
        )

    def _lookup_average_from_csv(self, step: int) -> float:
        csv_path = self.current_measurements_csv
        if csv_path is None or (not csv_path.exists()):
            return float("nan")
        try:
            with open(csv_path, "r", encoding="utf-8") as f:
                r = csv.reader(f)
                header = next(r, None)
                if not header:
                    return float("nan")
                if "dat_average" not in header:
                    return float("nan")
                avg_idx = header.index("dat_average")
                step_idx = header.index("step") if "step" in header else 0
                latest = float("nan")
                for row in r:
                    if not row or len(row) <= max(avg_idx, step_idx):
                        continue
                    try:
                        latest = float(row[avg_idx])
                    except Exception:
                        latest = float("nan")
                    try:
                        row_step = int(float(row[step_idx]))
                    except Exception:
                        row_step = None
                    if row_step == int(step):
                        return latest
                return latest
        except Exception:
            return float("nan")

    def _should_show_bo_corrector_heatmap(self, cfg: Optional[OptimizerConfig] = None) -> bool:
        cfg = cfg or self.last_run_cfg
        if cfg is None:
            return False
        return str(getattr(cfg, "method", "")).upper() == "BO" and list(getattr(cfg, "params", [])) == CORRECTOR_KNOBS

    def _set_measurement_position(self, values):
        self._measurement_position = dict(values)
        self._measurement_blink_on = bool(values)
        self.gallery_widget.set_measurement_position(values, visible=bool(values))
        if values:
            self._measurement_blink_timer.start()
        else:
            self._measurement_blink_timer.stop()

    def _blink_measurement_position(self):
        self._measurement_blink_on = not self._measurement_blink_on
        self.gallery_widget.set_measurement_position(
            self._measurement_position, visible=self._measurement_blink_on)

    def _clear_gallery(self):
        self._set_measurement_position({})
        self.gallery_widget.clear()

    def _populate_gallery(self, png_paths: List[Path], *, bo_main_layout: bool = False):
        # Every generated plot remains visible; grid adapts on every resize.
        self.gallery_widget.set_plots(png_paths)

    def _refresh_gf_gallery_live(self, *, bo_data_only_1d: bool = False):
        cfg = self.last_run_cfg
        csv_path = self.current_measurements_csv
        out_dir = self.last_out_dir
        if cfg is None or out_dir is None or csv_path is None:
            return
        X, y, yerr, chosen_by, average = self._load_measurements_from_csv(csv_path, cfg)
        if y.size == 0 and not (bo_data_only_1d and str(cfg.method).upper() == "BO"):
            return
        if self._is_sequential_method(cfg.method):
            fit = build_gf_axiswise_fit(cfg, X, y, chosen_by=chosen_by, yerr=yerr)
        else:
            mode_fit = "diag" if all(p in LINEAR_KNOBS for p in cfg.params) else "full"
            fit = _IPBSM_OPT.fit_scan_gaussian(cfg, X, y, mode_fit)
        saved = plot_results(
            cfg=cfg,
            out_dir=out_dir,
            X=X,
            y=y,
            yerr=yerr,
            fit=fit,
            boot=None,
            chosen_by=chosen_by,
            average=average,
            average_pause_ratio=float(getattr(cfg, "average_pause_ratio", 0.80)),
            include_1d=True,
            bo_data_only_1d=bool(bo_data_only_1d),
            discarded_rows=self.resume_discarded_rows,
        )
        png_saved = [p for p in saved if str(p).lower().endswith(".png")]
        self._populate_gallery(
            sorted(png_saved, key=lambda p: str(p)),
            bo_main_layout=bool(bo_data_only_1d and str(getattr(cfg, "method", "")).upper() == "BO"),
        )

    def _refresh_bo_corrector_gallery_live(self):
        cfg = self.last_run_cfg
        csv_path = self.current_measurements_csv
        out_dir = self.last_out_dir
        if cfg is None or out_dir is None or csv_path is None or (not self._should_show_bo_corrector_heatmap(cfg)):
            return
        X, y, _, _, _ = self._load_measurements_from_csv(csv_path, cfg)
        if y.size == 0:
            return
        saved = plot_bo_gp_heatmap(
            cfg=cfg,
            out_dir=out_dir,
            X=X,
            y=y,
        )
        png_saved = [p for p in saved if str(p).lower().endswith(".png")]
        self._populate_gallery(sorted(png_saved, key=lambda p: str(p)))

    def _reset_live_history(self):
        self._set_measurement_position({})
        self.live_eval_index = []
        self.live_modulation = []
        self.live_best = []
        self.live_average = []
        self.live_average_limit = None
        self.live_chosen_by = []
        self.live_discarded_eval_index = []
        self.live_discarded_modulation = []
        self.live_discarded_average = []
        self.live_discarded_chosen_by = []
        self.resume_discarded_rows = []
        self._set_bo1d_trace(None)
        self._redraw_live_plot()

    def _set_bo1d_trace(self, trace: Optional[Dict[str, Any]]) -> None:
        self.bo1d_trace = dict(trace or {}) if trace else None
        visible = bool(self.bo1d_trace and self.bo1d_trace.get("x_grid"))
        self.bo1d_canvas.setVisible(visible)
        self._redraw_bo1d_plot()

    def _redraw_bo1d_plot(self) -> None:
        self.bo1d_ax_obj.clear()
        self.bo1d_ax_acq.clear()
        trace = dict(self.bo1d_trace or {})
        if not trace:
            self.bo1d_canvas.draw_idle()
            return

        x_grid = np.asarray(trace.get("x_grid", []), dtype=float)
        y_mean = np.asarray(trace.get("y_mean", []), dtype=float)
        y_std = np.asarray(trace.get("y_std", []), dtype=float)
        acq = np.asarray(trace.get("acquisition", []), dtype=float)
        x_obs = np.asarray(trace.get("x_obs", []), dtype=float)
        y_obs = np.asarray(trace.get("y_obs", []), dtype=float)
        chosen_x = float(trace.get("chosen_x", float("nan")))
        chosen_acq = float(trace.get("chosen_acq", float("nan")))
        axis_name = str(trace.get("axis", "Parameter"))
        y_label = str(trace.get("y_label", "Objective"))
        acq_label = str(trace.get("acquisition_label", "Acquisition"))
        direction = str(trace.get("direction", "maximize")).lower()
        note = str(trace.get("note", "") or "")

        if x_grid.size and y_mean.size == x_grid.size and y_std.size == x_grid.size:
            lo_band = y_mean - y_std
            hi_band = y_mean + y_std
            mask = np.isfinite(x_grid) & np.isfinite(lo_band) & np.isfinite(hi_band)
            if np.any(mask):
                self.bo1d_ax_obj.fill_between(
                    x_grid[mask], lo_band[mask], hi_band[mask],
                    color="#cfe8ff", alpha=0.65, label="Surrogate ±1σ",
                )
            mean_mask = np.isfinite(x_grid) & np.isfinite(y_mean)
            if np.any(mean_mask):
                self.bo1d_ax_obj.plot(
                    x_grid[mean_mask], y_mean[mean_mask],
                    linestyle="--", linewidth=1.8, color="#1d4ed8", label="Surrogate mean",
                )

        obs_mask = np.isfinite(x_obs) & np.isfinite(y_obs)
        if np.any(obs_mask):
            self.bo1d_ax_obj.plot(
                x_obs[obs_mask], y_obs[obs_mask],
                linestyle="None", marker="o", markersize=6,
                color="#111827", label="Measured points",
            )

        if np.isfinite(chosen_x):
            self.bo1d_ax_obj.axvline(chosen_x, color="#b45309", linestyle=":", linewidth=1.6, label="Chosen x")
            self.bo1d_ax_acq.axvline(chosen_x, color="#b45309", linestyle=":", linewidth=1.6)

        acq_mask = np.isfinite(x_grid) & np.isfinite(acq)
        if np.any(acq_mask):
            self.bo1d_ax_acq.plot(
                x_grid[acq_mask], acq[acq_mask],
                color="#d97706", linewidth=1.8, label=f"{acq_label} acquisition",
            )
        if np.isfinite(chosen_x) and np.isfinite(chosen_acq):
            self.bo1d_ax_acq.plot(
                [chosen_x], [chosen_acq],
                linestyle="None", marker="o", markersize=7,
                color="#92400e", label="Chosen: max acquisition",
            )

        goal_text = "higher is better" if direction == "maximize" else "lower is better"
        self.bo1d_ax_obj.set_title(f"1D BO surrogate for {axis_name} ({goal_text})")
        self.bo1d_ax_obj.set_ylabel(y_label)
        self.bo1d_ax_obj.grid(True, alpha=0.3)
        if note:
            self.bo1d_ax_obj.text(
                0.01, 0.98, note,
                transform=self.bo1d_ax_obj.transAxes,
                ha="left", va="top", fontsize=8.5, color="#475569",
            )

        self.bo1d_ax_acq.set_title("Why this point was chosen")
        label_scan_axis(self.bo1d_ax_acq, axis_name, self.last_run_cfg)
        if axis_name in ZSCAN_KNOBS:
            self.bo1d_ax_obj.ticklabel_format(axis="x", style="plain", useOffset=False)
        self.bo1d_ax_acq.set_ylabel(acq_label)
        self.bo1d_ax_acq.grid(True, alpha=0.3)

        handles_obj, labels_obj = self.bo1d_ax_obj.get_legend_handles_labels()
        if handles_obj:
            self.bo1d_ax_obj.legend(loc="best", fontsize=8)
        handles_acq, labels_acq = self.bo1d_ax_acq.get_legend_handles_labels()
        if handles_acq:
            self.bo1d_ax_acq.legend(loc="best", fontsize=8)
        self.bo1d_canvas.draw_idle()

    def _prime_live_history(self, warm_start_rows: List[Dict], discarded_rows: Optional[List[Dict]] = None) -> None:
        self.live_eval_index = []
        self.live_modulation = []
        self.live_best = []
        self.live_average = []
        self.live_average_limit = None
        self.live_chosen_by = []
        self.live_discarded_eval_index = []
        self.live_discarded_modulation = []
        self.live_discarded_average = []
        self.live_discarded_chosen_by = []
        best = None
        ratio = float(getattr(self.last_run_cfg, "average_pause_ratio", self.avg_pause_ratio.value()))
        for idx, item in enumerate(warm_start_rows, start=1):
            if str(item.get("chosen_by", "")).startswith("SET["):
                continue
            y = float(item.get("y", float("nan")))
            if not np.isfinite(y):
                continue
            best = y if best is None else max(best, y)
            step = int(item.get("step", idx))
            self.live_eval_index.append(step)
            self.live_modulation.append(y)
            self.live_best.append(best)
            self.live_chosen_by.append(str(item.get("chosen_by", "warm_start")))
            dat = dict(item.get("dat", {}) or {})
            try:
                avg = float(dat.get("average", float("nan")))
            except Exception:
                avg = float("nan")
            self.live_average.append(avg)
            if self.live_average_limit is None and np.isfinite(avg):
                self.live_average_limit = float(avg) * ratio
        for item in list(discarded_rows or []):
            try:
                step = int(item.get("step", len(self.live_eval_index) + len(self.live_discarded_eval_index) + 1))
                y = float(item.get("y", float("nan")))
            except Exception:
                continue
            if not np.isfinite(y):
                continue
            self.live_discarded_eval_index.append(step)
            self.live_discarded_modulation.append(y)
            self.live_discarded_chosen_by.append(str(item.get("chosen_by", "warm_start_discarded")))
            dat = dict(item.get("dat", {}) or {})
            try:
                avg = float(dat.get("average", float("nan")))
            except Exception:
                avg = float("nan")
            self.live_discarded_average.append(avg)
        self._set_bo1d_trace(None)
        self._redraw_live_plot()

    def _redraw_live_plot(self):
        self.ax_live.clear()
        self.ax_live_avg.clear()
        if self.live_eval_index:
            xs = np.asarray(self.live_eval_index, float)
            ys_mod = np.asarray(self.live_modulation, float)
            chosen = list(self.live_chosen_by)
            method = self.method_box.currentText().upper()
            span_edges = None

            if method == "BO" and len(chosen) == len(xs):
                init_idx = [
                    k for k, cb in enumerate(chosen)
                    if isinstance(cb, str) and cb.startswith("init_")
                ]
                if init_idx:
                    if xs.size >= 2:
                        left_edge = float(xs[0] - 0.5 * (xs[1] - xs[0]))
                        right_edge = float(xs[-1] + 0.5 * (xs[-1] - xs[-2]))
                    else:
                        left_edge = float(xs[0] - 0.5)
                        right_edge = float(xs[0] + 0.5)

                    init_last = max(init_idx)
                    if init_last < xs.size - 1:
                        split_edge = float(0.5 * (xs[init_last] + xs[init_last + 1]))
                    else:
                        split_edge = right_edge
                    span_edges = (left_edge, split_edge, right_edge)

                    self.ax_live.axvspan(left_edge, split_edge, color="#d8ecff", alpha=0.35, lw=0, zorder=0)
                    if split_edge < right_edge:
                        self.ax_live.axvspan(split_edge, right_edge, color="#fff0cc", alpha=0.35, lw=0, zorder=0)

            self.ax_live.plot(self.live_eval_index, self.live_modulation, marker="o", color="#1769aa", zorder=3)
            if span_edges is not None:
                left_edge, split_edge, right_edge = span_edges
                y_top = float(np.nanmax(ys_mod)) if ys_mod.size else 1.0
                if not np.isfinite(y_top):
                    y_top = 1.0
                self.ax_live.text((left_edge + split_edge) * 0.5, y_top, "Initial", ha="center", va="bottom", color="#355c7d")
                if split_edge < right_edge:
                    self.ax_live.text((split_edge + right_edge) * 0.5, y_top, "BO", ha="center", va="bottom", color="#8a5a12")
            ys_avg = np.asarray(self.live_average, float)
            n_avg = min(len(self.live_eval_index), ys_avg.size)
            if n_avg > 0:
                self.ax_live_avg.plot(
                    self.live_eval_index[:n_avg],
                    ys_avg[:n_avg],
                    marker="o",
                    color="#2e8b57",
                )
                lim = float(self.live_average_limit) if self.live_average_limit is not None else float("nan")
                if np.isfinite(lim):
                    self.ax_live_avg.axhline(
                        lim,
                        color="#8a5a12",
                        linestyle="--",
                        linewidth=1.2,
                        label=f"Pause limit: {lim:.3f}",
                    )
                    self.ax_live_avg.legend(loc="best")
        if self.live_discarded_eval_index:
            self.ax_live.plot(
                self.live_discarded_eval_index,
                self.live_discarded_modulation,
                linestyle="None",
                marker="x",
                color="#dc2626",
                markersize=8,
                markeredgewidth=2.0,
                zorder=4,
            )
            xs_disc = np.asarray(self.live_discarded_eval_index, float)
            ys_disc = np.asarray(self.live_discarded_average, float)
            disc_mask = np.isfinite(xs_disc) & np.isfinite(ys_disc)
            if np.any(disc_mask):
                self.ax_live_avg.plot(
                    xs_disc[disc_mask],
                    ys_disc[disc_mask],
                    linestyle="None",
                    marker="x",
                    color="#dc2626",
                    markersize=8,
                    markeredgewidth=2.0,
                )
        self.ax_live.set_title("IPBSM modulation vs evaluation")
        self.ax_live.set_ylabel("Modulation")
        self.ax_live.grid(True, alpha=0.3)
        self.ax_live_avg.set_title("IPBSM average vs evaluation")
        self.ax_live_avg.set_xlabel("Evaluation")
        self.ax_live_avg.set_ylabel("Average")
        self.ax_live_avg.grid(True, alpha=0.3)
        self.canvas.draw_idle()

    def _on_save_config(self):
        try:
            cfg = self._collect_config()
        except Exception as e:
            QMessageBox.warning(self, "Save config", str(e))
            return
        payload = asdict(cfg)
        payload["output_base_dir"] = self.output_dir_edit.text().strip()
        payload["zscan_sigma"] = float(self.zscan_sigma_box.value())
        path, _ = QFileDialog.getSaveFileName(self, "Save config", self.output_dir_edit.text().strip() or str(default_output_base_dir()), "JSON (*.json)")
        if not path:
            return
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        self._set_status(f"Status: config saved -> {path}", state="info")

    def _on_load_config(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load config", self.output_dir_edit.text().strip() or str(default_output_base_dir()), "JSON (*.json)")
        if not path:
            return
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        self._set_config_to_ui(payload)
        self._set_status(f"Status: config loaded -> {path}", state="info")

    def _build_run_output_dir(self, base_dir: Path, tag: str, suffix: str = "ipbsm-bo") -> Path:
        year_dir = base_dir / tag[:4]
        return year_dir / f"{tag}-{suffix}"

    def _run_output_suffix(self, method: str) -> str:
        return "ipbsm-seq" if self._is_sequential_method(method) else "ipbsm-bo"

    @staticmethod
    def _check_extension_origin(params, origin):
        # Never fall back to capturing a fresh origin for an archived run.
        if set(params).intersection(LINEAR_KNOBS):
            positions = origin.get("linear_base_positions", {})
            magnets = origin.get("linear_magnets", list(positions))
            if not magnets or not all(np.isfinite(positions.get(mag, {}).get(axis, np.nan))
                                      for mag in magnets for axis in ("x", "y")):
                raise ValueError("Missing or invalid saved linear magnet positions.")
        if set(params).intersection(NONLINEAR_KNOBS):
            currents = origin.get("nonlinear_base_currents", {})
            magnets = origin.get("nonlinear_magnets", list(currents))
            if not magnets or not all(np.isfinite(currents.get(mag, np.nan)) for mag in magnets):
                raise ValueError("Missing or invalid saved nonlinear magnet currents.")
        for axis in set(params).intersection(ZSCAN_KNOBS):
            if not np.isfinite(origin.get("zscan_base_values", {}).get(axis, np.nan)):
                raise ValueError(f"Missing or invalid saved {axis} origin.")

    def _on_extend_bo(self):
        if self.worker is not None and self.worker.isRunning():
            return
        base = self.output_dir_edit.text().strip() or str(default_output_base_dir())
        folder = QFileDialog.getExistingDirectory(
            self, "Select a BO run folder containing measurements and config.json", base)
        if not folder:
            return
        try:
            directory = Path(folder).resolve()
            files = sorted(directory.glob("measurements*.csv"))
            if len(files) != 1:
                raise ValueError("Choose one run folder containing a single measurements CSV.")
            path = files[0]
            saved = json.loads((directory / "config.json").read_text(encoding="utf-8"))
            origin = self._load_resume_origin_state(path)
            rows = self._load_warm_start_rows(path, strict=True)
            remaining = _IPBSM_OPT.bo_extension_capacity(saved, origin, rows)
            if str(saved.get("acquisition", "EI")).upper() != "EI":
                raise ValueError("Extend BO requires a run with EI acquisition.")
            self._check_extension_origin(saved["params"], origin)
            maximum = min(remaining, self.bo_max_steps.maximum() - len(rows))
            if maximum < 1:
                raise ValueError("No additional points available within the scan grid and step limit.")
        except Exception as exc:
            QMessageBox.warning(self, "Cannot extend BO", str(exc))
            return

        dialog = ExtendBODialog(self, path, saved, len(rows), maximum)
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            additional = dialog.additional.value()
        finally:
            dialog.deleteLater()
        try:
            # Keep the extension separate from the interrupted-run resume path.
            self.resume_file_edit.clear()
            self._set_config_to_ui(dict(saved, output_base_dir=base, bo_stop_on_low_acq=True))
            cfg = self._collect_config(defer_z=True)
            _IPBSM_OPT.validate_resume(cfg, path, rows, origin)
            cfg.bo_max_steps = cfg.max_steps = len(rows) + additional
            cfg.n_init_random = min(cfg.n_init_random, len(rows))
            cfg.bo_extension = dict(source=str(path), previous_points=len(rows),
                                    additional_points=additional)
        except Exception as exc:
            QMessageBox.warning(self, "Cannot extend BO", str(exc))
            return
        self._start_run(cfg, str(path), rows, [], origin)

    def _on_run(self):
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.warning(self, "Busy", "Optimizer is running.")
            return

        try:
            cfg = self._collect_config(defer_z=True)
        except Exception as e:
            QMessageBox.warning(self, "Invalid config", str(e))
            return

        warm_start_rows: List[Dict] = []
        warm_start_rows_all: List[Dict] = []
        resume_discarded_rows: List[Dict] = []
        baseline_state: Optional[Dict[str, Any]] = None

        resume_path_text = self.resume_file_edit.text().strip()
        if resume_path_text:
            try:
                resume_path = Path(resume_path_text).expanduser().resolve()
                warm_start_rows_all = self._load_warm_start_rows(resume_path)
                baseline_state = self._load_resume_origin_state(resume_path)
                _IPBSM_OPT.validate_resume(cfg, resume_path, warm_start_rows_all, baseline_state)
            except Exception as e:
                QMessageBox.warning(self, "Resume file error", str(e))
                return
            if not warm_start_rows_all:
                QMessageBox.warning(self, "Resume file error", "Resume CSV did not contain any valid measurements.")
                return
            resume_params = list(warm_start_rows_all[0]["x"].keys())
            if resume_params != list(cfg.params):
                QMessageBox.warning(
                    self,
                    "Resume file mismatch",
                    "Selected knobs do not match the resume CSV.\n"
                    f"Current: {cfg.params}\n"
                    f"Resume: {resume_params}",
                )
                return
            if isinstance(baseline_state, dict) and "scan_mode_label" in baseline_state:
                resume_mode = str(baseline_state.get("scan_mode_label", ""))
                if resume_mode and resume_mode != str(cfg.scan_mode_label):
                    QMessageBox.warning(
                        self,
                        "Resume file mismatch",
                        "Selected Sigma Mode does not match the resume machine origin.\n"
                        f"Current: {cfg.scan_mode_label}\n"
                        f"Resume: {resume_mode}",
                    )
                    return
            warm_start_rows, resume_discarded_rows = self._split_resume_rows_for_remeasure(warm_start_rows_all)

        self._start_run(cfg, resume_path_text, warm_start_rows, resume_discarded_rows, baseline_state)

    def _start_run(self, cfg, resume_path_text, warm_start_rows, resume_discarded_rows, baseline_state):
        tag = now_tag()
        output_base_dir = Path(self.output_dir_edit.text().strip() or str(default_output_base_dir())).expanduser()
        out_dir = self._build_run_output_dir(
            output_base_dir,
            tag,
            suffix=self._run_output_suffix(cfg.method),
        )
        try:
            out_dir.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            QMessageBox.warning(self, "Cannot create run folder", str(exc))
            return
        self.last_out_dir = out_dir
        self.last_run_cfg = cfg
        self.total_progress.update_progress({})
        self.stop_flag = StopFlag()
        try:
            ctrl = self._make_controller(cfg, baseline_state=baseline_state)
            baseline_state = ctrl.ensure_machine_origin(cfg.params)
            _IPBSM_OPT.bind_zscan_origin(cfg, baseline_state)
            self.current_machine_origin = baseline_state
        except Exception as e:
            QMessageBox.critical(self, "Controller error", str(e))
            return

        lock_axis = {"2-8": "M8LY", "30": "M30LY", "174": "M174LY"}.get(str(cfg.scan_mode_label), "M30LY")
        lock_pos = float("nan")
        if "Z scan knob" in cfg.params:
            lock_pos = cfg.param_origins["Z scan knob"]
        else:
            try:
                lock_info = self.interface.get_zscan_status(scan_mode_label=cfg.scan_mode_label)
                lock_axis = str(lock_info.get("axis", lock_axis))
                lock_pos = float(lock_info.get("position", float("nan")))
            except Exception:
                pass
        self._zscan_display_lock = {
            "mode": str(cfg.scan_mode_label),
            "axis": lock_axis,
            "position": lock_pos,
        }
        opt = Optimizer(
            controller=ctrl,
            config=cfg,
            out_dir=out_dir,
            stop_flag=self.stop_flag,
            warm_start_data=warm_start_rows,
            resume_pending_row=resume_discarded_rows[0] if resume_discarded_rows else None,
        )
        self.current_measurements_csv = Path(opt.measurements_csv_path)
        self.worker = OptimizerWorker(opt)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker.pause_requested.connect(self._on_pause_requested)

        self.resume_discarded_rows = list(resume_discarded_rows)
        if warm_start_rows or resume_discarded_rows:
            self._prime_live_history(warm_start_rows, discarded_rows=resume_discarded_rows)
        else:
            self._reset_live_history()
        self._clear_gallery()
        self._set_done_scan_knobs([])
        self._run_selected_knobs = list(cfg.params)
        self._run_controller = ctrl
        self._run_state_channels = []
        self._run_initial_values = {}
        describe_fn = getattr(ctrl, "describe_machine_setpoint_channels", None)
        if callable(describe_fn):
            try:
                info = describe_fn(list(cfg.params))
                self._run_state_channels = [str(ch) for ch in list(info.get("channels", []))]
                self._run_initial_values = {str(k): float(v) for k, v in dict(info.get("initial", {})).items()}
            except Exception:
                self._run_state_channels = []
                self._run_initial_values = {}
        if not self._run_state_channels:
            self._run_state_channels = [f"knob:{p}" for p in cfg.params]
            self._run_initial_values = {f"knob:{p}": float(cfg.param_origins.get(p, 0.0)) for p in cfg.params}
        self._run_current_values = dict(self._run_initial_values)
        self._run_final_values = dict(self._run_initial_values)
        self._run_best_y = float("-inf")
        self._set_run_knob_state_params(self._run_state_channels)
        self._update_run_knob_state_table()
        self.result_lbl.setText("Result: running...")
        self.log_box.clear()
        self.run_btn.setEnabled(False)
        self.extend_bo_btn.setEnabled(False)
        self.gf_sigma_btn.setEnabled(False)
        self.reset_sigma_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self._set_status(
            f"Status: RUNNING {cfg.method} | "
            + (f"step={len(opt.X)}/{max(1, cfg.bo_max_steps)} | " if not self._is_sequential_method(cfg.method) else "")
            + f"knobs={', '.join(cfg.params)}",
            state="running",
        )
        if self._is_sequential_method(cfg.method):
            first_axis = [cfg.params[0]] if cfg.params else []
            self._set_active_scan_knobs(first_axis)
        else:
            self._set_active_scan_knobs(list(cfg.params))
        self._append_log(
            f"Run started: method={cfg.method} acquisition={cfg.acquisition} kernel={cfg.gp_kernel} params={cfg.params}"
        )
        self._append_log(
            f"GP: mode={cfg.hyperparameter_mode} preset={cfg.hyperparameter_preset_version} "
            f"z_kernel={cfg.zscan_kernel} z_init={cfg.zscan_initial_points} "
            f"signal/noise=variance ({cfg.gp_signal_var:.6g}/{cfg.gp_noise_var:.6g})"
        )
        self._append_log(
            f"origin={cfg.param_origins} sigma={cfg.init_sigma} bounds={cfg.bounds} n_init={cfg.n_init_random} max_steps={cfg.bo_max_steps}"
        )
        self._append_log(f"Outputs: one timestamped measurements CSV and machine_origin.json will be saved under {out_dir}")
        if cfg.bo_extension:
            self._append_log(f"Extend BO: {len(warm_start_rows)} saved + "
                             f"{cfg.bo_extension['additional_points']} new, EI stop={cfg.bo_stop_on_low_acq}")
        elif resume_discarded_rows:
            self._append_log(f"Resume: re-measuring step {resume_discarded_rows[0]['step']} first.")
        if warm_start_rows:
            self._append_log(
                f"Warm start: loaded {len(warm_start_rows)} previous measurements from {resume_path_text}"
            )
            last_best = max(float(item.get("y", float("-inf"))) for item in warm_start_rows)
            self._append_log(f"Warm start: best previous modulation={last_best:.6f}")
            if baseline_state:
                self._append_log("Warm start: machine origin snapshot loaded from previous run")
            else:
                self._append_log("Warm start: origin snapshot file was not found, current machine state will be used as origin")
        self.tabs.setCurrentWidget(self.main_tab)
        if str(cfg.method).upper() == "BO":
            self._refresh_gf_gallery_live(bo_data_only_1d=True)
            self.main_view_stack.setCurrentIndex(1)
        self.worker.start()
        self._refresh_zscan_status_label()

    def _on_stop(self):
        if self.worker is None or (not self.worker.isRunning()):
            return
        if self._rf_popup is not None:
            self.worker.optimizer.stop_during_rf_pause()
            return
        self.worker.request_manual_pause()
        self._set_status("Status: pause requested after current measurement", state="paused")

    def _resume_measurement_from_pause(self, should_continue, **kwargs):
        if should_continue:
            self._set_measurement_position(self._measurement_position)
        else:
            self._set_measurement_position({})
        self.worker.resume_from_pause(should_continue, **kwargs)

    def _on_pause_requested(self, info: dict):
        self._measurement_blink_timer.stop()
        reason = str(info.get("reason", ""))
        if reason == "operation_error":
            operation = str(info.get("operation", "IPBSM operation"))
            error_type = str(info.get("error_type", "Error"))
            message = str(info.get("message", ""))
            step = info.get("step", "?")
            x = info.get("x", {})
            x_txt = " ".join(f"{k}={float(v):+.4f}" for k, v in x.items()) if isinstance(x, dict) else ""

            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle("Operation Error")
            details = (
                f"{operation} failed during optimization.\n"
                f"step={step}\n"
                f"type={error_type}\n"
                f"{message}\n\n"
                f"{x_txt}"
            )
            remote_prompt = "Please check that the 'Remote' checkbox on the Fringe Scan GUI is ON."
            if operation == "get_ipbsm" and error_type == "TimeoutError" and remote_prompt in message:
                box.setTextFormat(Qt.TextFormat.PlainText)
                box.setText(remote_prompt)
                box.setInformativeText("Timeout error")
                box.setDetailedText(details)
                box.setStyleSheet(
                    "QLabel#qt_msgbox_label { font-size: 22px; font-weight: 700; min-width: 480px; max-width: 560px; }"
                    "QLabel#qt_msgbox_informativelabel { font-size: 16px; }"
                    "QPushButton { font-size: 16px; min-width: 110px; padding: 10px 14px; }"
                )
                prompt_label = box.findChild(QLabel, "qt_msgbox_label")
                if prompt_label is not None:
                    prompt_label.setWordWrap(True)
            else:
                box.setText(details)
            resume_btn = box.addButton("Resume", QMessageBox.ButtonRole.AcceptRole)
            stop_btn = box.addButton("Save and End", QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(resume_btn)
            box.exec()

            if self.worker is None:
                return
            if box.clickedButton() is stop_btn:
                self.stop_flag.request_stop()
                self._set_status(f"Status: stop requested after {operation} error", state="warning")
                self._resume_measurement_from_pause(False)
            else:
                self._set_status(f"Status: retrying after {operation} error", state="running")
                self._resume_measurement_from_pause(True)
            return

        if reason == "current_drop_to_zero":
            magnets = list(info.get("magnets", []))
            target = dict(info.get("target", {}))
            readback = dict(info.get("readback", {}))
            rows = []
            for mag in magnets:
                rows.append(
                    f"{mag}: target={float(target.get(mag, float('nan'))):+.4f} A, "
                    f"readback={float(readback.get(mag, float('nan'))):+.4f} A"
                )
            body = "\n".join(rows) if rows else str(info.get("message", "Current dropped near 0 A."))

            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle("Current Drop Detected")
            box.setText(
                "One or more nonlinear-magnet currents dropped near 0 A after setting.\n\n"
                f"{body}"
            )
            resume_btn = box.addButton("Resume", QMessageBox.ButtonRole.AcceptRole)
            stop_btn = box.addButton("Save and End", QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(resume_btn)
            box.exec()

            if self.worker is None:
                return
            if box.clickedButton() is stop_btn:
                self.stop_flag.request_stop()
                self._set_status("Status: stop requested after current drop", state="warning")
                self._resume_measurement_from_pause(False)
            else:
                self._set_status("Status: retrying after current drop", state="running")
                self._resume_measurement_from_pause(True)
            return

        if reason == "manual_pause":
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Question)
            box.setWindowTitle("Pause Requested")
            box.setText(
                f"Current measurement finished.\n"
                f"step={info.get('step', '?')}\n"
                f"y={float(info.get('y', float('nan'))):.6f}\n"
                f"best={float(info.get('best_y', float('nan'))):.6f}"
            )
            resume_btn = box.addButton("Resume", QMessageBox.ButtonRole.AcceptRole)
            stop_btn = box.addButton("Save and End", QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(resume_btn)
            box.exec()

            if self.worker is None:
                return
            if box.clickedButton() is stop_btn:
                self.stop_flag.request_stop()
                self._set_status("Status: stop requested from pause", state="warning")
                self._resume_measurement_from_pause(False)
            else:
                self._set_status("Status: re-measuring paused point", state="running")
                self._resume_measurement_from_pause(True, remeasure_current_point=True)
            return

        avg = float(info.get("average", float("nan")))
        baseline = float(info.get("baseline_average", float("nan")))
        threshold = float(info.get("threshold_average", float("nan")))
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Average Warning")
        box.setText(
            f"Average dropped below threshold.\n"
            f"step={info.get('step', '?')}\n"
            f"average={avg:.6f}\n"
            f"baseline={baseline:.6f}\n"
            f"threshold={threshold:.6f}"
        )
        resume_btn = box.addButton("Resume", QMessageBox.ButtonRole.AcceptRole)
        stop_btn = box.addButton("Save and End", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(resume_btn)
        box.exec()

        if self.worker is None:
            return
        if box.clickedButton() is stop_btn:
            self.stop_flag.request_stop()
            self._set_status("Status: stop requested from average warning", state="warning")
            self._resume_measurement_from_pause(False)
        else:
            self._set_status("Status: re-measuring warning point", state="running")
            self._resume_measurement_from_pause(True, remeasure_current_point=True)

    def _on_progress(self, payload: dict):
        step = int(payload.get("step", 0))
        info = payload.get("info", {})
        if "overall_progress" in info:
            self.total_progress.update_progress(info["overall_progress"])
        phase = str(info.get("phase", ""))
        if phase == "rf_pause":
            if self._rf_popup is not None:
                self._rf_popup.close()
                self._rf_popup.deleteLater()
                self._rf_popup = None
            reason = info["message"]
            if reason:
                from Knobs.rf_power_popup import show_power_pause
                self._rf_popup = show_power_pause(self, reason)
                self.stop_btn.setText("STOP")
                self._set_status(reason, state="paused")
            else:
                self.stop_btn.setText("PAUSE")
                if self.stop_flag.is_stopped():
                    self._set_status("Status: finishing run", state="info")
                else:
                    self._set_status("Status: continuing after RF recovery", state="running")
            return
        bo1d_trace = dict(info.get("bo1d_trace", {}) or {})
        if bo1d_trace:
            self._set_bo1d_trace(bo1d_trace)
            if str(getattr(self.last_run_cfg, "method", "")).upper() != "BO":
                self.main_view_stack.setCurrentIndex(0)
        y = info.get("y", None)
        best_y = info.get("best_y", None)
        chosen_by = str(info.get("chosen_by", ""))
        if phase == "init" and (not chosen_by):
            # Some progress payloads for init points do not include chosen_by.
            # Normalize to an init_* tag so live BO shading can detect init region.
            chosen_by = "init_live"
        x = info.get("x", {})
        x_map = dict(x) if isinstance(x, dict) else {}
        if str(getattr(self.last_run_cfg, "method", "")).upper() == "BO":
            if phase == "measuring":
                self._set_measurement_position(x_map)
                self.main_view_stack.setCurrentIndex(1)
            elif phase in {"init", "loop", "reuse", "resume_remeasure", "discarded_measurement",
                           "model_fit", "acquisition", "final_apply", "stop"}:
                self._set_measurement_position({})

        if x_map and self._run_state_channels and phase != "final_apply":
            machine_vals = self._compute_machine_values_for_display(x_map)
            if machine_vals:
                for ch in self._run_state_channels:
                    if ch in machine_vals:
                        self._run_current_values[ch] = float(machine_vals[ch])

        if phase == "discarded_measurement":
            try:
                avg = float(info.get("average", float("nan")))
            except Exception:
                avg = float("nan")
            if not np.isfinite(avg):
                avg = self._lookup_average_from_csv(step)
            self.live_discarded_eval_index.append(step)
            self.live_discarded_modulation.append(float(y) if y is not None else float("nan"))
            self.live_discarded_average.append(float(avg))
            self.live_discarded_chosen_by.append(chosen_by)
            self.resume_discarded_rows.append({
                "step": int(step),
                "x": dict(x_map),
                "y": float(y) if y is not None else float("nan"),
                "y_err": float(info.get("y_err", float("nan"))),
                "chosen_by": chosen_by,
                "dat": {
                    "average": float(avg),
                },
            })
            try:
                threshold_average = float(info.get("threshold_average", float("nan")))
            except Exception:
                threshold_average = float("nan")
            if np.isfinite(threshold_average):
                self.live_average_limit = threshold_average
            self._redraw_live_plot()

        if y is not None and phase in ("init", "loop", "axis_finalize", "resume_remeasure"):
            try:
                avg = float(info.get("average", float("nan")))
            except Exception:
                avg = float("nan")
            if not np.isfinite(avg):
                avg = self._lookup_average_from_csv(step)
            self.live_eval_index.append(step)
            self.live_modulation.append(float(y))
            self.live_best.append(float(best_y) if best_y is not None else float(y))
            self.live_average.append(float(avg))
            self.live_chosen_by.append(chosen_by)
            try:
                threshold_average = float(info.get("threshold_average", float("nan")))
            except Exception:
                threshold_average = float("nan")
            if np.isfinite(threshold_average):
                self.live_average_limit = threshold_average
            elif self.live_average_limit is None and np.isfinite(avg):
                ratio = float(getattr(self.last_run_cfg, "average_pause_ratio", self.avg_pause_ratio.value()))
                self.live_average_limit = float(avg) * ratio
            self._redraw_live_plot()
            try:
                y_now = float(y)
            except Exception:
                y_now = float("nan")
            if np.isfinite(y_now) and x_map:
                if y_now >= float(self._run_best_y):
                    self._run_best_y = y_now
                    machine_best = self._compute_machine_values_for_display(x_map)
                    if machine_best:
                        for ch in self._run_state_channels:
                            if ch in machine_best:
                                self._run_final_values[ch] = float(machine_best[ch])
        if y is not None:
            method_live = str(getattr(self.last_run_cfg, "method", self.method_box.currentText())).upper()
            if self._is_sequential_method(method_live):
                axis_live = str(info.get("axis", "")).strip() or self._axis_from_chosen_by(chosen_by)
                if axis_live in self.knob_checks:
                    self._set_active_scan_knobs([axis_live])
                self._refresh_gf_gallery_live()
            elif method_live == "BO":
                if self.last_run_cfg is not None:
                    self._set_active_scan_knobs(list(self.last_run_cfg.params))
                self._refresh_gf_gallery_live(bo_data_only_1d=True)
                self.main_view_stack.setCurrentIndex(1)
        if y is not None:
            self._refresh_zscan_status_label()

        pos_txt = ""
        if isinstance(x, dict) and x:
            pos_txt = " ".join(f"{k}={float(v):+.4f}" for k, v in x.items())

        if phase == "model_fit":
            self._append_log(f"step={int(info.get('step_next', step)):02d} fitting surrogate/model")
        elif phase == "acquisition":
            self._append_log(
                f"step={int(info.get('step_next', step)):02d} evaluating acquisition max={float(info.get('max_acq', float('nan'))):.6g}"
            )
        elif phase == "measuring":
            x_txt = " ".join(f"{k}={float(v):+.4f}" for k, v in x.items()) if isinstance(x, dict) else ""
            self._append_log(
                f"step={int(step):02d} setting candidate by={chosen_by} {x_txt}".strip()
            )
        elif phase == "reuse":
            self._append_log(
                f"step={int(step):02d} reusing previous measurement from step={int(info.get('reuse_from_step', 0))}"
            )
        elif phase == "axis_set":
            self._append_log(f"{info['axis']} target {info['x']} uses step {info['reuse_from_step']} (no new measurement)")
        elif phase == "final_apply":
            x_txt = " ".join(f"{k}={float(v):+.4f}" for k, v in x.items()) if isinstance(x, dict) else ""
            final_strategy = str(info.get("final_strategy", "") or "")
            apply_label = "sequential final knobs" if final_strategy.startswith("sequential_") else "best knobs"
            self._append_log(
                f"final apply: setting {apply_label} best_y={float(info.get('best_y', float('nan'))):.6f} {x_txt}".strip()
            )
        elif phase == "resume_remeasure":
            self._append_log(
                f"step={int(step):02d} re-measured discarded resume point by={chosen_by}"
            )
        elif phase == "discarded_measurement":
            self._append_log(
                f"step={int(step):02d} discarded measurement by={chosen_by} reason={info.get('reason', '')}"
            )

        if y is not None:
            line = (
                f"step={step:02d} phase={phase} by={chosen_by} "
                f"mod={float(y):.6f} best={float(best_y) if best_y is not None else float(y):.6f} {pos_txt}"
            ).strip()
            self._append_log(line)

        if phase == "stop":
            stop_msg = f"stop reason={info.get('reason', '')}"
            if "y" in info:
                stop_msg += f" y={float(info.get('y', float('nan'))):.6f}"
            if "max_acq" in info:
                stop_msg += (
                    f" max_acq={float(info.get('max_acq', float('nan'))):.6g}"
                    f" threshold={float(info.get('threshold', float('nan'))):.6g}"
                    f" streak={int(info.get('streak', 0))}"
                )
            self._append_log(stop_msg)
        elif phase == "axis_done":
            axis_done = str(info.get("axis", "")).strip()
            if axis_done in self.knob_checks:
                done_set = set(self._done_scan_knobs)
                done_set.add(axis_done)
                self._set_done_scan_knobs(list(done_set))
        elif phase == "warn":
            if info.get("axis") in ZSCAN_KNOBS and str(info.get("reason", "")).startswith("gf_fit_unavailable"):
                self._refresh_zscan_status_label()
            self._append_log(
                f"warning reason={info.get('reason', '')} message={info.get('message', '')}"
            )

        method_live = str(getattr(self.last_run_cfg, "method", self.method_box.currentText())).upper()
        if not self._is_sequential_method(method_live) and (y is not None or phase in {"model_fit", "acquisition", "measuring", "final_apply", "stop"}):
            limit = max(1, int(getattr(self.last_run_cfg, "bo_max_steps", self.bo_max_steps.value())))
            detail = ""
            if y is not None:
                detail = f" | modulation={float(y):.6f} | best={float(best_y) if best_y is not None else float(y):.6f}"
            elif phase == "acquisition":
                metric = str(getattr(self.last_run_cfg, "acquisition", "EI"))
                detail = f" | max {metric}={float(info.get('max_acq', float('nan'))):.6g}"
            elif phase == "model_fit":
                detail = " | fitting model"
            elif phase == "measuring":
                detail = " | measuring"
            elif phase == "final_apply":
                detail = " | applying final knobs"
            if phase == "stop":
                detail += f" | {info.get('reason', '')}"
            self._set_status(
                f"Status: {'STOPPING' if phase == 'stop' else 'RUNNING'} {method_live} | step={step}/{limit}{detail}",
                state="running",
            )
        if self._run_selected_knobs:
            self._update_run_knob_state_table()

    def _on_failed(self, msg: str):
        self._set_measurement_position({})
        self.run_btn.setEnabled(True)
        self.extend_bo_btn.setEnabled(True)
        self.gf_sigma_btn.setEnabled(True)
        self.reset_sigma_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.worker = None
        self._zscan_display_lock = None
        self._set_active_scan_knobs([])
        self._set_done_scan_knobs([])
        self._run_selected_knobs = []
        self._run_state_channels = []
        self._run_initial_values = {}
        self._run_current_values = {}
        self._run_final_values = {}
        self._run_best_y = float("-inf")
        self._run_controller = None
        self._set_run_knob_state_params([])
        self._set_status("Status: FAILED", state="error")
        self._append_log(msg)
        self._refresh_zscan_status_label()
        QMessageBox.critical(self, "Failed", msg)

    def _show_apply_failure(self, out):
        reason = out.get("best_apply_error") or "Final setting was not confirmed"
        self._set_done_scan_knobs([])
        self._run_current_values.clear()
        self._run_final_values.clear()
        self._update_run_knob_state_table()
        self._set_status("Status: FINAL APPLY FAILED", state="error")
        self.result_lbl.setText(f"Final setting NOT confirmed\nTarget: {out.get('best_x')}\n{reason}")
        self._append_log(f"Final apply failed: {reason}")

    def _on_finished(self, out: dict):
        self._set_measurement_position({})
        self.run_btn.setEnabled(True)
        self.extend_bo_btn.setEnabled(True)
        self.gf_sigma_btn.setEnabled(True)
        self.reset_sigma_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.worker = None
        self._zscan_display_lock = None
        self._set_active_scan_knobs([])

        out_dir = Path(out.get("out_dir", "")) if out.get("out_dir") else self.last_out_dir
        apply_failed = bool(out.get("best_x")) and not out.get("best_apply_ok", False)
        if apply_failed:
            self._show_apply_failure(out)
        if out_dir is None:
            if not apply_failed:
                self._set_status("Status: finished", state="success")
            self.current_measurements_csv = None
            self._run_controller = None
            return

        cfg = self.last_run_cfg or self._collect_config()
        if str(getattr(cfg, "method", "")).upper() == "BO":
            self._set_done_scan_knobs(list(cfg.params))
        self._run_selected_knobs = list(getattr(cfg, "params", []) or [])
        csv_path = Path(out.get("measurements_csv", "")) if out.get("measurements_csv") else (out_dir / "measurements.csv")
        X, y, yerr, chosen_by, average = self._load_measurements_from_csv(csv_path, cfg)

        if not len(y) and apply_failed:
            self.current_measurements_csv = None
            self._run_controller = None
            return
        if not len(y):
            self._set_done_scan_knobs([])
            self._set_status("Status: finished | no valid measurements", state="warning")
            self.result_lbl.setText(f"No valid measurements; no plots to export.\nSaved folder: {out_dir}")
            self._append_log(f"Finished without valid measurements. Saved run: {out_dir}")
            self.current_measurements_csv = None
            self._run_controller = None
            self._refresh_zscan_status_label()
            return

        if self._is_sequential_method(cfg.method):
            fit = build_gf_axiswise_fit(cfg, X, y, chosen_by=chosen_by, yerr=yerr)
        else:
            mode_fit = "diag" if all(p in LINEAR_KNOBS for p in cfg.params) else "full"
            fit = _IPBSM_OPT.fit_scan_gaussian(cfg, X, y, mode_fit)
        saved = plot_results(
            cfg=cfg,
            out_dir=out_dir,
            X=X,
            y=y,
            yerr=yerr,
            fit=fit,
            boot=None,
            chosen_by=chosen_by,
            average=average,
            average_pause_ratio=float(getattr(cfg, "average_pause_ratio", 0.80)),
            include_1d=True,
            bo_data_only_1d=bool(str(getattr(cfg, "method", "")).upper() == "BO"),
            discarded_rows=self.resume_discarded_rows,
        )
        png_saved = [p for p in saved if str(p).lower().endswith(".png")]
        if self._is_sequential_method(cfg.method):
            self._populate_gallery(sorted(png_saved, key=lambda p: str(p)))
        elif str(getattr(cfg, "method", "")).upper() == "BO":
            self._populate_gallery(sorted(png_saved, key=lambda p: str(p)), bo_main_layout=True)
            self.main_view_stack.setCurrentIndex(1)

        if apply_failed:
            self._set_done_scan_knobs([])
            self.current_measurements_csv = None
            self._run_controller = None
            self._refresh_zscan_status_label()
            self._save_tempfiles_export(png_saved, Path(out_dir))
            return

        best_x = out.get("best_x", {})
        best_y = float(out.get("best_y", float("nan")))
        final_strategy = str(out.get("final_strategy", "") or "")
        best_apply_ok = bool(out.get("best_apply_ok", False))
        best_knob_line = ", ".join(
            f"{k}={float(v):+.4f}" if isinstance(v, (int, float)) else f"{k}={v}"
            for k, v in dict(best_x or {}).items()
        ) or "-"
        modulation_label = "Final modulation" if final_strategy.startswith("sequential_") else "Best modulation"
        if out.get("final_reuse_from_step") is not None:
            modulation_label += f" (reused step {out['final_reuse_from_step']})"
        knobs_label = "Final knobs" if final_strategy.startswith("sequential_") else "Best knobs"
        self.result_lbl.setText(
            "Result\n"
            f"{modulation_label}: {best_y:.6f}\n"
            f"{knobs_label}: {best_knob_line}\n"
            f"Saved folder: {Path(out_dir).name} (full path in log)"
        )
        if self._run_state_channels and isinstance(best_x, dict):
            machine_best = self._compute_machine_values_for_display(best_x)
            if machine_best:
                for ch in self._run_state_channels:
                    if ch in machine_best:
                        v = float(machine_best[ch])
                        self._run_current_values[ch] = v
                        self._run_final_values[ch] = v
        self._update_run_knob_state_table()
        progress = "" if self._is_sequential_method(cfg.method) else f" | step={len(y)}/{max(1, cfg.bo_max_steps)}"
        self._set_status(f"Status: finished{progress}", state="success")
        self._append_log(f"Finished: {modulation_label.lower()}={best_y:.6f}")
        self._append_log(f"{knobs_label}: {best_x}")
        self._append_log(f"Measurements CSV: {csv_path}")
        gf_dat_files = list(out.get("gf_scan_dat_files", []) or [])
        if gf_dat_files:
            self._append_log(f"Sequential dat exports: {len(gf_dat_files)} file(s)")
            for path in gf_dat_files:
                self._append_log(f"  {path}")
        gf_dat_error = str(out.get("gf_scan_dat_error", "") or "")
        if gf_dat_error:
            self._append_log(f"Sequential dat export failed: {gf_dat_error}")
        if best_apply_ok:
            self._append_log("Best knobs were applied to the machine before exit.")

        self._append_log(f"Saved analysis files: {len(saved)}")
        self.current_measurements_csv = None
        self._run_controller = None
        self._refresh_zscan_status_label()
        self._save_tempfiles_export(png_saved, Path(out_dir))

    def _save_tempfiles_export(self, plots: List[Path], out_dir: Path) -> None:
        if not plots:
            return
        try:
            if not IPBSM_TEMPFILES_DIR.is_dir():
                raise FileNotFoundError(f"Save directory not found: {IPBSM_TEMPFILES_DIR}")
            name = f"{out_dir.name}-plots-{uuid.uuid4().hex[:12]}.png"
            destination = save_plot_montage(plots, IPBSM_TEMPFILES_DIR / name)
            self._append_log(f"Combined plot saved: {destination}")
        except Exception as exc:
            self._append_log(f"tempfiles export failed: {exc}")
            QMessageBox.warning(self, "Save failed", f"{exc}\n\nPlots are already saved in the normal output directory.")

def main():
    app = QApplication([])
    w = MainWindow()
    w.resize(1440, 900)
    w.show()
    app.exec()


if __name__ == "__main__":
    main()
