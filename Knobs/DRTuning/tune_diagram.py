"""Live fractional working points and low-order betatron resonances."""
from datetime import datetime
from math import hypot

import numpy as np
from matplotlib.collections import LineCollection
from Knobs.DRCorrection.gui import Plot


from .tune_resonance import DEFAULT_RESONANCE_ORDER, resonance_label, resonance_lines


class TuneDiagram(Plot):
    def __init__(self, *, vertical_readback_is_complement):
        super().__init__()
        self.max_order=DEFAULT_RESONANCE_ORDER
        self.vertical_readback_is_complement = vertical_readback_is_complement

    def reset(self):
        if hasattr(self,'axes'):
            self.points.clear()
            self.history.set_data([],[]);self.latest.set_data([],[])
            self.axes.set_title('Waiting for a measured tune pair')
            self.canvas.draw_idle()
            return
        self.figure.clear()
        self.axes = ax = self.figure.subplots()
        self.set_resonance_order(self.max_order)
        ax.set(xlim=(0, .5), ylim=(0, .5), xlabel='Fractional horizontal tune Qx',
               ylabel='Fractional vertical tune Qy', title='Waiting for a measured tune pair')
        ax.set_aspect('equal', adjustable='box')
        self.history, = ax.plot([], [], 'o', ms=4, color='#2571a8')
        self.latest, = ax.plot([], [], 'o', ms=8, color='#c43e27')
        self.points = []
        self.canvas.draw_idle()

    def set_resonance_order(self,order_limit):
        self.max_order=order_limit
        if not hasattr(self,'axes'):return
        ax=self.axes
        for collection in list(ax.collections):collection.remove()
        self.lines = list(resonance_lines(order_limit))
        styles = [('black', '-'), ('#555555', '-'), ('#888888', '--'), ('#aaaaaa', ':')]
        for order, (color, style) in enumerate(styles[:order_limit], 1):
            segments = [segment for line_order, _, _, _, segment in self.lines if line_order == order]
            ax.add_collection(LineCollection(segments, colors=color, linestyles=style,
                                            linewidths=1.1, label=f'Order {order}'))
        ax.legend(loc='upper right', fontsize='small', ncol=2)
        if getattr(self,'points',[]):
            self.update_title()
        self.canvas.draw_idle()

    def show_point(self, name, current, tunes):
        pair = np.asarray(tunes, dtype=float)
        if pair.shape != (2,) or not np.isfinite(pair).all():
            return
        if not hasattr(self, 'points'):
            self.reset()
        qx, qy = pair % 1.
        if self.vertical_readback_is_complement:
            qy = 1. - qy
        self.points.append((qx, qy))
        qx_history, qy_history = np.asarray(self.points).T
        self.history.set_data(qx_history, qy_history)
        self.latest.set_data([qx], [qy])
        self.last_measurement=(name,current,datetime.now().strftime('%H:%M:%S'))
        self.update_title()
        self.canvas.draw_idle()

    def update_title(self):
        name,current,stamp=self.last_measurement
        qx,qy=self.points[-1]
        def distance(line):
            _, m, n, p, _ = line
            return abs(m*qx + n*qy - p)/hypot(m, n)
        nearest = min(self.lines, key=distance)
        _, m, n, p, _ = nearest
        self.axes.set_title(f'Last measured {stamp}   {name}   {current:+.3f} A\n'
                            f'Qx {qx:.5f}   Qy {qy:.5f}   |   {resonance_label(m,n,p)}   '
                            f'distance {distance(nearest):.5f}', fontsize=10)
