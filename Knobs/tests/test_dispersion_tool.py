"""Standalone dispersion acquisition and export through the offline entry points."""
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtCore import QEventLoop, QTimer
from PyQt6.QtWidgets import QApplication

from Knobs import dispersion
from Knobs.GUIs.Dispersion_GUI import DispersionWindow


class DispersionToolTests(unittest.TestCase):
    def test_failed_restore_is_reported_even_after_successful_read(self):
        interface = Mock(wraps=dispersion._DemoInterface(2))
        interface.reset_energy.side_effect = [None, RuntimeError("readback timeout")]
        with self.assertRaisesRegex(RuntimeError, "restoration failed.*readback timeout"):
            dispersion.measure_dispersion(interface)
        self.assertEqual(interface.get_bpms.call_count, 2)

    def test_missing_target_preserves_measured_orbits(self):
        with patch.object(dispersion, "target_dispersion_mm", side_effect=FileNotFoundError("twiss")):
            result, target, warning = dispersion.acquire("demo", 2)
        self.assertIn("twiss", warning)
        self.assertEqual(target, {})
        self.assertTrue(np.all(np.isfinite(result.eta_x)))

    def test_demo_window_measure_and_save(self):
        app = QApplication.instance() or QApplication([])
        window = DispersionWindow()
        self.addCleanup(window.close)
        self.assertFalse(window.save.isEnabled())
        window.measure.click()
        self.assertFalse(window.close())
        loop = QEventLoop()
        window.worker.finished.connect(loop.quit)
        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(loop.quit)
        timer.start(5000)
        loop.exec()
        app.processEvents()
        self.assertEqual(window.table.rowCount(), 8)
        self.assertTrue(window.save.isEnabled())
        self.assertIn("8/8 valid BPMs", window.summary.text())
        with TemporaryDirectory() as directory:
            window.directory.setText(directory)
            window.save.click()
            path, = Path(directory).glob("*.csv")
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 8)
            first = rows[0]
            self.assertEqual(first["bpm"], "MB2X")
            self.assertEqual(first["source"], "demo")
            self.assertEqual(first["nominal_samples"], "10")
            self.assertEqual(float(first["dp_over_p"]), -0.002)
            self.assertAlmostEqual(float(first["eta_x_mm"]), 120 + 18 * np.sin(1))
            self.assertAlmostEqual(float(first["eta_y_mm"]), 8 * np.cos(1))
            self.assertEqual(float(first["target_eta_x_mm"]), 120)
            self.assertEqual(len(window.plot.ax_h.lines), 2)
            self.assertEqual(len(window.plot.ax_v.lines), 2)
