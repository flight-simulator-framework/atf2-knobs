"""Operator interface for the archived-ring local emittance adviser."""
from datetime import datetime
from importlib.util import find_spec
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout,
    QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .emittance_agent import COILS, live_snapshot, recommend, reference
from .presentation import button, group, scroll, table_style


class EmittanceAgentPanel(QWidget):
    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.data = None
        ref = reference()
        body = QWidget()
        layout = QVBoxLayout(body)
        title, config = group('Local emittance adviser')
        layout.addWidget(title)
        note = QLabel(f"Reference optics: {ref['reference']}. Two fitted pyAT rings at the XSR source BH1R.27. "
                      "Compare skew trim probes for SF1R.24 and SD1R.8. All scans run locally.")
        note.setWordWrap(True)
        config.addWidget(note)
        form = QFormLayout()
        config.addLayout(form)
        self.engine = QComboBox()
        self.engine.addItem('Reference equilibrium grid', 'grid')
        self.engine.addItem('Calculate equilibrium with pyAT', 'tracking')
        if find_spec('at') is None:
            item = self.engine.model().item(1)
            item.setEnabled(False)
            self.engine.setToolTip('Install accelerator-toolbox 0.9.0 for fresh equilibrium calculations.')
        form.addRow('Physics calculation', self.engine)
        self.machine = QCheckBox('Use machine skew readbacks, calibration and limits for this scan')
        self.machine.setEnabled(owner.backend.identity.startswith('epics:'))
        config.addWidget(self.machine)
        self.center = []
        for name in COILS:
            spin = QDoubleSpinBox()
            spin.setRange(-1., 1.)
            spin.setDecimals(3)
            spin.setSingleStep(.25)
            form.addRow(name+' offset from reference [10⁻³ m⁻¹]', spin)
            self.center.append(spin)
        self.step = QDoubleSpinBox()
        self.step.setDecimals(3)
        self.step.setRange(.001, 1.)
        self.step.setSingleStep(.25)
        self.step.setValue(.5)
        form.addRow('Probe step [10⁻³ m⁻¹]', self.step)
        self.run = button('Evaluate probes', self.evaluate, True)
        config.addWidget(self.run)
        self.status = QLabel('Select a starting point and evaluate the two rings.')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.next_action = QLabel()
        self.next_action.setWordWrap(True)
        layout.addWidget(self.next_action)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(['Δ SF / SD\n[10⁻³ m⁻¹]', 'Δ mode εy [%]\nanchored / refit',
                                              'Δ XSR [µm]\nanchored / refit', 'Δ trim current [A]\nSF / SD'])
        self.table.setMinimumHeight(225)
        table_style(self.table)
        layout.addWidget(self.table)
        self.measurement = QLabel()
        self.measurement.setWordWrap(True)
        layout.addWidget(self.measurement)
        layout.addWidget(button('Compare latest XSR emittance worksheet', self.compare_worksheet))
        layout.addStretch()
        outer = QVBoxLayout(self)
        outer.addWidget(scroll(body))
        self.machine.toggled.connect(self.mode_changed)
        for field in self.center+[self.step]:
            field.valueChanged.connect(self.invalidate)
        self.engine.currentIndexChanged.connect(self.invalidate)

    def mode_changed(self, enabled):
        for field in self.center:
            field.setEnabled(not enabled)
        self.invalidate()

    def invalidate(self, *_):
        self.data = None
        self.table.setRowCount(0)
        self.status.setText('Evaluate the current inputs.')
        self.next_action.clear()
        self.measurement.clear()

    def evaluate(self):
        self.invalidate()
        manual = [w.value() for w in self.center]
        step, engine = self.step.value(), self.engine.currentData()
        machine = self.machine.isChecked()
        def work(progress):
            snapshot = live_snapshot(self.owner.backend) if machine else None
            start = snapshot['center'] if machine else manual
            progress(5, 'Comparing local equilibrium predictions')
            return recommend(start, step, engine, snapshot, self.owner.service.check_cancel)
        self.owner.start(work, self.show_result, label='Evaluate local emittance probes',
                         show_plot=False, monitor_rf=False)

    def show_result(self, result):
        self.data = result
        rows, baseline = result['rows'], result['baseline']
        method = ('Bilinear interpolation of the 9 × 9 equilibrium grid' if result['engine']=='grid'
                  else 'Fresh pyAT 6D equilibrium calculation')
        a, b = result['center']
        self.status.setText(f"{method}. Starting offsets {a:+.3f}, {b:+.3f} × 10⁻³ m⁻¹. "
                            f"Anchored / refit baselines: mode εy {baseline[0][0]:.2f} / {baseline[1][0]:.2f} pm, "
                            f"XSR {baseline[0][1]:.3f} / {baseline[1][1]:.3f} µm. Other optics held at reference.")
        snapshot = self.data['snapshot']
        if snapshot:
            current = ' / '.join(f'{x:.4f}' for x in snapshot['currents'])
            gains = ' / '.join(f'{x:.5g}' for x in snapshot['scale'])
            self.status.setText(self.status.text()+f" Readbacks SF / SD: {current} A. "
                                f"SAD calibration SF / SD: {gains} m⁻¹/A.")
        self.table.setRowCount(len(rows))
        def pair(values, fmt):
            return ' / '.join(format(x, fmt) for x in values)
        for i, row in enumerate(rows):
            fields = [pair(row['delta'], '+.3f'), pair([100*x for x in row['fractions']], '+.2f'),
                      pair(row['delta_xsr'], '+.3f'), pair(row['delta_A'], '+.3f') if row['delta_A'] is not None else '—']
            for j, value in enumerate(fields):
                self.table.setItem(i, j, QTableWidgetItem(value))
        single = next((r for r in rows if r['worst']<0 and r['delta'].count(0.)==1), None)
        if single:
            index = next(i for i, value in enumerate(single['delta']) if value)
            action = f"First verification probe: {COILS[index]} {single['delta'][index]:+.3f} × 10⁻³ m⁻¹. "
            opposite = [-value for value in single['delta']]
            if any(row['delta'] == opposite for row in rows):
                action += "Compare + and − about the starting point, returning to baseline between probes. "
            else:
                action += "Compare the listed step with repeated baseline measurements at this probe width. "
            action += "Check horizontal-steerer → vertical BPM response, vertical dispersion and XSR at matched charge."
        else:
            action = 'No shared improving single-coil step in these bounds. Measure cross-plane response before choosing a trim.'
        probe = reference()['probe']
        self.next_action.setText(action+f" Ranking uses the smaller predicted improvement across the two models. "
                                 f"At the reference SF +0.500 / SD −0.500 probe, {probe['improved']}/{probe['total']} "
                                 "alternate rings predicted improvement. Other steps lack ensemble validation.")
        self.owner.log('Local emittance adviser: '+self.status.text()+' '+action)

    def compare_worksheet(self):
        measured = self.owner.emittance_panel.result
        if not self.data or not measured or measured['monitor']!='SR':
            self.measurement.setText('Evaluate probes and calculate an SR result in XSR emittance to compare the operating points.')
            return
        m = measured['planes']['y']
        baseline = self.data['baseline']
        stamp = datetime.fromtimestamp(measured['created_unix_s']).strftime('%Y-%m-%d %H:%M')
        self.measurement.setText(
            f"Worksheet calculated {stamp}: {m['inputs']['sigma_um']:.3f} µm, βy {m['inputs']['beta_m']:.3f} m, "
            f"apparent σy²/βy {m['apparent_pm_rad']:.2f} pm. "
            f"Measured minus model XSR: {m['inputs']['sigma_um']-baseline[0][1]:+.3f} / "
            f"{m['inputs']['sigma_um']-baseline[1][1]:+.3f} µm. "
            "A comparison across machine states does not identify a preferred ring.")
