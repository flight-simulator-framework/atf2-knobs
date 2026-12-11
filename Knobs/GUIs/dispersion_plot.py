import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


def _autoscale_with_min(ax, data, min_half_range):
    arr = np.asarray(data, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        ax.set_ylim(-min_half_range, min_half_range)
        return
    dmin = float(arr.min())
    dmax = float(arr.max())
    center = 0.5 * (dmin + dmax)
    span = dmax - dmin
    half = 0.5 * span * 1.2
    if half <= 0.0:
        half = min_half_range
    half = max(half, min_half_range)
    ax.set_ylim(center - half, center + half)


class DispersionPlotWidget(FigureCanvas):
    def __init__(self, parent=None):
        fig = Figure(tight_layout=True)
        ax1, ax2 = fig.subplots(2, 1, sharex=True)
        super().__init__(fig)
        self.setParent(parent)
        self.ax_h = ax1
        self.ax_v = ax2
        self.ax_h.set_ylabel("ηx [mm]")
        self.ax_v.set_ylabel("ηy [mm]")
        self.ax_v.set_xlabel("S [m]")

    def update_dispersion(
            self,
            s_m: np.ndarray,
            eta_x: np.ndarray,
            eta_y: np.ndarray,
            eta_x0: np.ndarray | None,
            eta_y0: np.ndarray | None,
            axis_label="S [m]",
            auto_range=False,
    ):
        self.ax_h.clear()
        self.ax_v.clear()

        # baseline
        if eta_x0 is not None and len(eta_x0) == len(s_m):
            self.ax_h.plot(s_m, eta_x0, color="0.7", linestyle="--", label="H Target Dispersion")
        if eta_y0 is not None and len(eta_y0) == len(s_m):
            self.ax_v.plot(s_m, eta_y0, color="0.7", linestyle="--", label="V Target Dispersion")

        self.ax_h.plot(s_m, eta_x, marker="o", label="H current")
        self.ax_v.plot(s_m, eta_y, marker="o", label="V current")

        self.ax_h.set_ylabel("ηx [mm]")
        self.ax_v.set_ylabel("ηy [mm]")
        self.ax_v.set_xlabel(axis_label)

        if not auto_range:
            _autoscale_with_min(self.ax_h, eta_x, 1500.0)
            _autoscale_with_min(self.ax_v, eta_y, 200.0)

        self.ax_h.legend(loc="upper left")
        self.ax_v.legend(loc="upper left")

        self.draw()
