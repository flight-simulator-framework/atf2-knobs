"""One-button beam-based calibration in the 68-skew panel."""
from datetime import datetime

import numpy as np
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QLabel, QTableWidgetItem, QVBoxLayout, QWidget

from Knobs.data_paths import DRTUNING_DIRECTORY
from Knobs.DRCorrection.gui import Plot
from .beamtime_agent_gui import line, number, table
from .presentation import button
from .sf_cross import BASE, STEERERS, TRIMS, run_cross


def fmt(v):
    return "—" if v is None else f"{v:.3g}"


class SFCrossPanel(QWidget):
    result = pyqtSignal(str, object)
    failed = pyqtSignal(str)

    def __init__(self, panel):
        super().__init__()
        self.panel = panel
        self.blocks = {}
        layout = QVBoxLayout(self)
        self.step = number(.05, 10., 1., 2)
        self.step.setSingleStep(.1)
        self.step.setSuffix(" A")
        self.run = button("Measure coupling and calibrate 4 SF trims", self.start, primary=True)
        self.run.setEnabled(panel.current_control_available)
        layout.addLayout(line(self.run, QLabel("SF probe ±"), self.step))
        note = QLabel("ZH12R / ZH37R / ZV14R / ZV41R ±0.05 A · 10 BPM updates per point · "
                      "2 baselines, then SF + − − + · Restores all probes · No RF scan")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.summary = QLabel("Cross-plane ratios and signed SAD scale factors will appear here.")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.grid = table(["Probe", "± A", "BPMs", "Data µm", "SAD µm", "Noise µm", "S/N",
                           "Scale", "Cosine", "K₁ₛL/A¹", "Status"])
        self.grid.setRowCount(8)
        self.grid.verticalHeader().hide()
        self.grid.verticalHeader().setDefaultSectionSize(26)
        self.grid.setMinimumHeight(242)
        self.grid.setMaximumHeight(270)
        for i, col in enumerate(("Steerer response or SF-induced change", "Requested or trimmed half-span",
                "Common enabled BPMs", "Measured cross-plane RMS", "SAD cross-plane RMS",
                "Larger of sampling and repeat noise", "Measured RMS / noise RMS",
                "Signed projection of data onto SAD", "Signed shape agreement from −1 to +1",
                "Effective integrated skew strength in 10⁻³ m⁻¹/A (SAD rotated lens)",
                "Low S/N, inconsistent sign or shape suppresses the calibration estimate")):
            self.grid.horizontalHeaderItem(i).setToolTip(col)
        self.grid.cellClicked.connect(self.show_plot)
        layout.addWidget(self.grid)
        self.plot = Plot()
        layout.addWidget(self.plot, 1)
        self.note = QLabel("SAD reference · 14 Dec 2026 · ¹ Units of 10⁻³ m⁻¹/A. "
                           "Calibration estimates are diagnostic only. Select a row to inspect the BPM pattern.")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.file = QLabel()
        self.file.setWordWrap(True)
        layout.addWidget(self.file)
        self.result.connect(self.display)
        self.failed.connect(self.summary.setText)
        self.reset()

    def reset(self):
        self.blocks.clear()
        self.grid.clearContents()
        for i, n in enumerate((*STEERERS, *TRIMS)):
            self.grid.setItem(i, 0, QTableWidgetItem(n))
        self.plot.figure.clear()
        self.plot.canvas.draw_idle()

    def display(self, key, block):
        self.blocks[key] = block
        result = block.get("result")
        if result is None:
            self.grid.setItem(4+TRIMS.index(key), 10, QTableWidgetItem("Skipped"))
            self.grid.item(4+TRIMS.index(key), 10).setToolTip(block["skipped"])
            self.panel.owner.log(f"{key} · Skipped · {block['skipped']}")
            return
        if key == BASE:
            self.summary.setText(f"ZH → y   {result['ZH_to_y']:.2%}      ZV → x   {result['ZV_to_x']:.2%}"
                                 "      ·      RMS ratio of cross to main response")
            rows = list(enumerate(result["steerers"].values()))
        else:
            rows = [(4+TRIMS.index(key), result)]
        for i, r in rows:
            strength = r.get("effective_sad_K1L_per_A")
            values = [block.get("step_A", .05), len(result["bpms"]), r["measured_um"], r["model_um"],
                      r["noise_um"], r["snr"], r["scale"], r["cosine"],
                      None if strength is None else strength*1000]
            for j, value in enumerate(values, 1):
                self.grid.setItem(i, j, QTableWidgetItem(fmt(value)))
            item = QTableWidgetItem(r["status"])
            item.setForeground(QColor("#177245" if r["status"] == "Resolved" else "#a44310"))
            item.setToolTip("Repeat scales: " + ", ".join(map(fmt, r["repeat_scales"])))
            self.grid.setItem(i, 10, item)
        self.show_plot(rows[0][0])

    def show_plot(self, row, *_):
        key = BASE if row < 4 else TRIMS[row-4]
        result = self.blocks.get(key, {}).get("result")
        if not result:
            return
        self.grid.selectRow(row)
        fig = self.plot.figure
        fig.clear()
        bpms = np.array([int(n[2:-1]) for n in result["bpms"]])
        order = np.argsort(bpms)
        items = [STEERERS[row]] if key == BASE else STEERERS
        axes = fig.subplots(1, 1, squeeze=False) if key == BASE else fig.subplots(2, 2, sharex=True)
        for ax, n in zip(axes.flat, items):
            r = result["steerers"][n]
            ax.axhline(0, color=".8", lw=.7)
            for field, style, color, label in (("prediction_um", "-", "#cd5b28", "SAD"),
                                               ("data_um", ".-", "#175f99", "Measured")):
                ax.plot(bpms[order], np.asarray(r[field])[order], style, color=color, lw=1, ms=4, label=label)
            ax.set_title(f"{key} · {n} → {'y' if n.startswith('ZH') else 'x'} · S/N {fmt(r['snr'])}", fontsize=9)
            ax.tick_params(labelsize=8)
        axes.flat[0].legend(loc="upper right", ncols=2, fontsize=8)
        fig.supxlabel("BPM number", fontsize=9)
        fig.supylabel("Cross response [µm]" if key == BASE else "Change in cross response [µm]", fontsize=9)
        self.plot.canvas.draw_idle()

    def start(self):
        owner = self.panel.owner
        stamp = datetime.now()
        path = DRTUNING_DIRECTORY / f"{stamp:%Y}" / f"sf_cross_{stamp:%Y%m%d_%H%M%S_%f}.json"
        fixed = set(owner.panels["orbit"].options.fixed_actuators) | set(owner.panels["skew"].options.fixed_actuators)
        excluded = tuple(owner.panels["dispersion"].options.excluded_bpms)
        step = self.step.value()
        self.reset()
        self.file.setText(str(path))
        self.summary.setText("Checking supplies and SAD reference…")
        owner.log("SF cross calibration: " + str(path))

        def work(progress):
            try:
                return run_cross(owner.backend, owner.service, self.panel.path, path, step, fixed, excluded,
                                 progress, self.result.emit)
            except Exception as exc:
                self.failed.emit(f"Interrupted · {exc}")
                raise

        def done(record):
            count = sum("result" in record["blocks"][n] for n in TRIMS)
            self.file.setText(f"{count}/4 SF scans measured · Starting currents restored · {path}")
        owner.start(work, done, label="SF cross calibration", pausable=True, show_plot=False,
                    manual_checkpoint=path)

