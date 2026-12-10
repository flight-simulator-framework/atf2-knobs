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
            segments = [line[-1] for line in self.lines if line[0] == order]
            ax.add_collection(LineCollection(segments, colors=color, linestyles=style,
                                            linewidths=1.1, label=f'Order {order}'))
        ax.legend(loc='upper right', fontsize='small', ncol=2)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='Fractional horizontal tune Qx',
               ylabel='Fractional vertical tune Qy', title='Waiting for a measured tune pair')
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
        x, y = pair % 1.
        self.points.append((x, y))
        xs, ys = np.asarray(self.points).T
        self.history.set_data(xs, ys)
        self.latest.set_data([x], [y])
        def distance(line):
            _, m, n, p, _ = line
            return abs(m*x + n*y - p)/hypot(m, n)
        nearest = min(self.lines, key=distance)
        _, m, n, p, _ = nearest
        stamp = datetime.now().strftime('%H:%M:%S')
        self.axes.set_title(f'Last measured {stamp}   {name}   {current:+.3f} A\n'
                            f'Qx {x:.5f}   Qy {y:.5f}   |   {resonance_label(m,n,p)}   '
                            f'distance {distance(nearest):.5f}', fontsize=10)
        self.canvas.draw_idle()
