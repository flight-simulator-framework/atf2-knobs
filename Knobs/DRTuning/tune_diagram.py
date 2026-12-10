"""Live fractional working points and low-order betatron resonances."""
from datetime import datetime
from math import gcd, hypot

import numpy as np
from matplotlib.collections import LineCollection
from Knobs.DRCorrection.gui import Plot


def resonance_lines():
    """Unique lines m Qx + n Qy = p in the fractional tune plane."""
    for order in range(1, 5):
        for m in range(order + 1):
            for n in sorted({order - m, m - order}):
                if m == 0 and n < 0:
                    continue
                for p in range(min(0, n), m + max(0, n) + 1):
                    if gcd(gcd(m, abs(n)), abs(p)) != 1:
                        continue
                    if n:
                        segment = [(0, p/n), (1, (p-m)/n)]
                    else:
                        segment = [(p/m, 0), (p/m, 1)]
                    yield order, m, n, p, segment


class TuneDiagram(Plot):
    def reset(self):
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
        for points, set_limits in ((xs, self.axes.set_xlim), (ys, self.axes.set_ylim)):
            set_limits(max(0., min(points)-.045), min(1., max(points)+.045))
        def distance(line):
            _, m, n, p, _ = line
            return abs(m*x + n*y - p)/hypot(m, n)
        nearest = min(self.lines, key=distance)
        _, m, n, p, _ = nearest
        terms = []
        for coefficient, variable in ((m, 'Qx'), (n, 'Qy')):
            if coefficient:
                number = str(abs(coefficient)) if abs(coefficient) != 1 else ''
                sign = (' − ' if coefficient < 0 else ' + ') if terms else ('−' if coefficient < 0 else '')
                terms.append(sign + number + variable)
        stamp = datetime.now().strftime('%H:%M:%S')
        self.axes.set_title(f'Last measured {stamp}   {name}   {current:+.3f} A\n'
                            f'Qx {x:.5f}   Qy {y:.5f}   |   {"".join(terms)} = {p}   '
                            f'distance {distance(nearest):.5f}', fontsize=10)
        self.canvas.draw_idle()
