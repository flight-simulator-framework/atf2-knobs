"""Standalone ATF2 EXT/FF dispersion measurement window."""
import sys
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QMainWindow, QPushButton, QSpinBox, QTabWidget, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Knobs.dispersion import SOURCES, acquire, default_directory, save_csv
from Knobs.GUIs.dispersion_plot import DispersionPlotWidget


class MeasurementThread(QThread):
    measured = pyqtSignal(object, object, str)
    failed = pyqtSignal(str)

    def __init__(self, source, samples, parent):
        super().__init__(parent)
        self.source = source
        self.samples = samples

    def run(self):
        try:
            result, target, warning = acquire(self.source, self.samples)
        except Exception as exc:
            self.failed.emit(f"Measurement failed: {exc}")
        else:
            self.measured.emit(result, target, warning)


class DispersionWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ATF2 · EXT/FF dispersion")
        self.resize(980, 720)
        self.worker = None
        self.last_run = None

        panel = QWidget()
        self.setCentralWidget(panel)
        layout = QVBoxLayout(panel)
        controls = QHBoxLayout()
        layout.addLayout(controls)
        self.source = QComboBox()
        for key, label in SOURCES.items():
            self.source.addItem(label, key)
        controls.addWidget(QLabel("Interface"))
        controls.addWidget(self.source)
        self.samples = QSpinBox()
        self.samples.setRange(1, 1000)
        self.samples.setValue(10)
        controls.addWidget(QLabel("Samples per orbit"))
        controls.addWidget(self.samples)
        controls.addStretch()
        self.measure = QPushButton("Measure dispersion")
        controls.addWidget(self.measure)

        tabs = QTabWidget()
        layout.addWidget(tabs, 1)
        profile = QWidget()
        plot_layout = QVBoxLayout(profile)
        self.plot = DispersionPlotWidget(profile)
        plot_layout.addWidget(NavigationToolbar2QT(self.plot, profile))
        plot_layout.addWidget(self.plot, 1)
        tabs.addTab(profile, "Dispersion profile")
        self.table = QTableWidget()
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        tabs.addTab(self.table, "BPM values")

        self.summary = QLabel("Ready to measure.")
        layout.addWidget(self.summary)
        output = QHBoxLayout()
        self.directory = QLineEdit(str(default_directory("demo")))
        browse = QPushButton("Browse…")
        self.save = QPushButton("Save CSV")
        self.save.setEnabled(False)
        output.addWidget(self.directory)
        output.addWidget(browse)
        output.addWidget(self.save)
        form = QFormLayout()
        form.addRow("Output directory", output)
        layout.addLayout(form)
        self.measure.clicked.connect(self._measure)
        self.save.clicked.connect(self._save)
        browse.clicked.connect(self._browse)

    def _browse(self):
        path = QFileDialog.getExistingDirectory(self, "Output directory", self.directory.text())
        if path:
            self.directory.setText(path)

    def _measure(self):
        if self.worker is not None:
            return
        for widget in (self.source, self.samples, self.measure, self.save):
            widget.setEnabled(False)
        self.statusBar().showMessage(f"Measuring nominal and shifted orbits · {self.source.currentText()}")
        self.worker = MeasurementThread(self.source.currentData(), self.samples.value(), self)
        self.worker.measured.connect(self._display)
        self.worker.failed.connect(self.statusBar().showMessage)
        self.worker.finished.connect(self._finished)
        self.worker.start()

    def _finished(self):
        self.worker.deleteLater()
        self.worker = None
        for widget in (self.source, self.samples, self.measure):
            widget.setEnabled(True)
        self.save.setEnabled(self.last_run is not None)

    def _display(self, result, target, warning):
        source = self.worker.source
        previous_source = self.last_run[0] if self.last_run else "demo"
        if self.directory.text() == str(default_directory(previous_source)):
            self.directory.setText(str(default_directory(source)))
        self.last_run = (source, result, target)
        eta_x, eta_y = result.eta_x, result.eta_y
        design = np.asarray([target.get(name, (np.nan, np.nan)) for name in result.names])
        order = np.argsort(result.positions, kind="stable")
        self.plot.update_dispersion(
            result.positions[order], eta_x[order], eta_y[order],
            design[order, 0] if target else None, design[order, 1] if target else None,
            axis_label=result.axis_label, auto_range=True)
        headers = ["BPM", result.axis_label, "ηx [mm]", "ηy [mm]", "Target ηx [mm]", "Target ηy [mm]"]
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setRowCount(len(result.names))
        for row, name in enumerate(result.names):
            self.table.setItem(row, 0, QTableWidgetItem(name))
            values = (result.positions[row], eta_x[row], eta_y[row], *design[row])
            for col, value in enumerate(values, 1):
                self.table.setItem(row, col, QTableWidgetItem(f"{value:.6g}" if np.isfinite(value) else "—"))
        self.table.resizeColumnsToContents()
        valid = np.count_nonzero(np.isfinite(eta_x) & np.isfinite(eta_y))
        self.summary.setText(f"{SOURCES[source]}   ·   {result.timestamp:%Y-%m-%d %H:%M:%S}   ·   "
                             f"Δp/p = {result.dp_over_p:+.6g}   ·   {valid}/{len(result.names)} valid BPMs")
        self.statusBar().showMessage(warning or "Measurement complete.")

    def _save(self):
        directory = self.directory.text().strip()
        if not directory:
            self.statusBar().showMessage("Choose an output directory.")
            return
        try:
            path = save_csv(Path(directory).expanduser(), *self.last_run)
        except OSError as exc:
            self.statusBar().showMessage(f"CSV save failed: {exc}")
            return
        self.statusBar().showMessage(f"Saved {path}")

    def closeEvent(self, event):
        if self.worker is not None:
            self.statusBar().showMessage("The measurement must finish before closing.")
            event.ignore()
        else:
            super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    window = DispersionWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
