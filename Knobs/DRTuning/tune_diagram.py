"""Live fractional working points and low-order betatron resonances."""
from datetime import datetime
from math import hypot

import numpy as np
from matplotlib.collections import LineCollection
from Knobs.DRCorrection.gui import Plot


from .tune_resonance import resonance_label, resonance_lines


class TuneDiagram(Plot):
    def reset(self):
        if hasattr(self,'axes'):
            self.points.clear()
            self.history.set_data([],[]);self.latest.set_data([],[])
            self.axes.set_title('Waiting for a measured tune pair')
            self.canvas.draw_idle()
            return
        self.figure.clear()
        self.axes = ax = self.figure.subplots()
        self.lines = list(resonance_lines())
        styles = [('black', '-'), ('#555555', '-'), ('#888888', '--'), ('#aaaaaa', ':')]
        for order, (color, style) in enumerate(styles, 1):
            segments = [[(qy,qx) for qx,qy in segment]
                        for line_order, _, _, _, segment in self.lines if line_order == order]
            ax.add_collection(LineCollection(segments, colors=color, linestyles=style,
                                            linewidths=1.1, label=f'Order {order}'))
        ax.legend(loc='upper right', fontsize='small', ncol=2)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='Fractional vertical tune Qy',
               ylabel='Fractional horizontal tune Qx', title='Waiting for a measured tune pair')
        ax.set_aspect('equal', adjustable='box')
        self.history, = ax.plot([], [], 'o', ms=4, color='#2571a8')
        self.latest, = ax.plot([], [], 'o', ms=8, color='#c43e27')
        self.points = []
        self.canvas.draw_idle()

    def show_point(self, name, current, tunes):
        pair = np.asarray(tunes, dtype=float)
        if pair.shape != (2,) or not np.isfinite(pair).all():
            return
        if not hasattr(self, 'points'):
            self.reset()
        qx, qy = pair % 1.
        self.points.append((qx, qy))
        qx_history, qy_history = np.asarray(self.points).T
        self.history.set_data(qy_history, qx_history)
        self.latest.set_data([qy], [qx])
        def distance(line):
            _, m, n, p, _ = line
            return abs(m*qx + n*qy - p)/hypot(m, n)
        nearest = min(self.lines, key=distance)
        _, m, n, p, _ = nearest
        stamp = datetime.now().strftime('%H:%M:%S')
        self.axes.set_title(f'Last measured {stamp}   {name}   {current:+.3f} A\n'
                            f'Qy {qy:.5f}   Qx {qx:.5f}   |   {resonance_label(m,n,p)}   '
                            f'distance {distance(nearest):.5f}', fontsize=10)
        self.canvas.draw_idle()
