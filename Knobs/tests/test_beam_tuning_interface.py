"""Offline checks at the BeamTuning and mOTR measurement boundaries."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np

from Knobs.GUIs.BeamTuning_GUI import MainWindow, _target_dispersion_mm
from Knobs.GUIs.IPBSM_Stability_GUI import StabilityWorker
from Knobs.mOTR_measurements import fit_otr_image


class MeasurementContractTests(unittest.TestCase):
    def test_dispersion_restores_after_offset_or_measurement_failure(self):
        bpm = {"names": ["B"], "x": [[1.]], "y": [[2.]], "tmit": [[1.]], "S": [0.]}
        for offset in (0., .01, RuntimeError("partial energy change")):
            interface = Mock()
            interface.get_bpms.side_effect = [bpm, RuntimeError("BPM unavailable")]
            interface.change_energy.side_effect = [offset]
            window = SimpleNamespace(interface=interface)
            MainWindow._MainWindow__measure_dispersion_button_clicked(window)
            self.assertEqual(interface.reset_energy.call_count, 2)
            self.assertEqual(interface.get_bpms.call_count, 2 if offset == .01 else 1)

    def test_orbit_display_filters_with_sysid_and_where_reuses_measurement(self):
        bpms = {"names": ["B", "A"], "x": [[1., 5.], [101., 7.]],
                "y": [[2., 3.], [4., 5.]], "tmit": [[1., 0.], [0., 0.]]}
        indices = {"A": 2, "B": 6, "ZH1": 4}
        interface = SimpleNamespace(get_bpms=Mock(return_value=bpms),
                                    get_elements_indices=lambda names: [indices[n] for n in names])
        combo = Mock()
        combo.currentText.return_value = "ZH1"
        window = SimpleNamespace(interface=interface, manual_corr_combobox=combo, orbit_plot=Mock(),
                                 _corrector_planes={"ZH1": "x"})
        where = MainWindow._MainWindow__where_button_clicked.__get__(window)
        window._MainWindow__where_button_clicked = where
        MainWindow._MainWindow__measure_orbit_button_clicked(window)
        where()
        interface.get_bpms.assert_called_once_with()
        self.assertEqual(window.orbit_plot.update_orbit.call_count, 2)
        args, kwargs = window.orbit_plot.update_orbit.call_args
        np.testing.assert_equal(args[0], [6., 2.])
        np.testing.assert_equal(args[1], [1., np.nan])
        np.testing.assert_equal(args[2], [2., np.nan])
        np.testing.assert_equal(kwargs["faulty"], [False, True])
        self.assertEqual(kwargs["axis_label"], "Sequence index")
        self.assertEqual(kwargs["corr_S"], 4)

    def test_dispersion_uses_matching_bpms_and_nominal_positions(self):
        nominal = {"names": ["B", "A", "C"], "x": [[1., 2., 3.], [101., 2., 3.]],
                   "y": [[3., 4., 5.], [3., 4., 5.]], "tmit": [[1., 1., 1.], [0., 1., 1.]],
                   "S": [7., 2., 9.]}
        shifted = {"names": ["C", "D", "B"], "x": [[4., 25., 3.]], "y": [[4., 35., 4.]],
                   "tmit": [[0., 1., 1.]]}
        interface = Mock()
        interface.get_bpms.side_effect = [nominal, shifted]
        interface.change_energy.return_value = .1
        window = SimpleNamespace(interface=interface, disp_plot=Mock(),
                                 _target_dispersion={"A": (10., 20.), "B": (30., 40.)})
        MainWindow._MainWindow__measure_dispersion_button_clicked(window)
        self.assertEqual(interface.method_calls, [call.reset_energy(), call.get_bpms(),
                         call.change_energy(), call.get_bpms(), call.reset_energy()])
        args, kwargs = window.disp_plot.update_dispersion.call_args
        for actual, expected in zip(args, ([7., 2., 9.], [20., np.nan, np.nan], [10., np.nan, np.nan],
                                          [30., 10., np.nan], [40., 20., np.nan]), strict=True):
            np.testing.assert_allclose(actual, expected)
        self.assertEqual(kwargs["axis_label"], "S [m]")

    def test_target_dispersion_uses_backend_units(self):
        interface = SimpleNamespace(get_target_dispersion=lambda names: ([1.], [-2.]))
        self.assertEqual(_target_dispersion_mm(interface, ["A"]), {"A": (1000., -2000.)})
        interface.target_dispersion_unit = "mm"
        self.assertEqual(_target_dispersion_mm(interface, ["A"]), {"A": (1., -2.)})
        with self.assertRaises(ValueError):
            _target_dispersion_mm(interface, ["A", "B"])

    def test_stability_csv_reuses_the_same_ict_measurement(self):
        ext, linac, dr = Mock(), Mock(), Mock()
        for monitor in (ext, linac, dr):
            monitor.ict_names = ["q"]
            monitor.get_bpms.return_value = {}
        ext.get_icts.return_value = {"names": ["q"], "charge": [4.5]}
        dr.get_xsr.return_value = {}
        row = StabilityWorker._collect_monitor_row(None, 0., {}, ext, linac, dr)
        self.assertEqual([row[p + "_ict_q"] for p in ("linac", "dr", "atf2")], [4.5] * 3)
        ext.get_icts.assert_called_once_with()
        linac.get_icts.assert_not_called()
        dr.get_icts.assert_not_called()

    def test_gaussian_fit_reports_absolute_rms_width(self):
        y, x = np.mgrid[-40:41, -40:41]
        image = np.exp(-.5 * ((x / 8.) ** 2 + (y / 4.) ** 2))
        result = fit_otr_image(image, 2., 3.)
        np.testing.assert_allclose([result["sigma_h_um"], result["sigma_v_um"]], [16., 12.])
