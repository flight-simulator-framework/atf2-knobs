"""Measured vertical orbit around a held manual bump."""
import gzip
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .model import name


@lru_cache(maxsize=1)
def ring_layout():
    """Longitudinal coordinates in the bundled lattice, with magnets at their centers."""
    path = Path(__file__).with_name('reference_rings') / 'refit.json.gz'
    with gzip.open(path, 'rt') as stream:
        elements = json.load(stream)['elements']
    s = 0.
    centers = {}
    for element in elements:
        length = element['Length']
        centers[element['FamName']] = s + length / 2
        s += length
    return centers, s


def draw_manual_orbit(ax, geometry, observed, excluded):
    centers, circumference = ring_layout()
    target = name(geometry['target'])
    target_s = centers[target]
    names = [name(bpm) for bpm in geometry['bpm_names']]
    positions = np.asarray(geometry['positions_m'], float)
    layout_positions = np.array([centers.get(bpm, np.nan) for bpm in names])
    positions = np.where(np.isfinite(positions), positions, layout_positions)
    # Unwrap the local part of the ring in beam order, including bumps across s=0.
    offset = (positions - target_s + circumference / 2) % circumference - circumference / 2
    n = len(names)
    delta = (np.asarray(observed['orbit_mm'], float) - np.asarray(geometry['reference_orbit_mm'], float))[n:]
    excluded = {name(bpm) for bpm in excluded}
    valid = np.asarray(observed['valid'], bool) & np.isfinite(delta) & np.isfinite(offset)
    valid &= ~np.isin(names, list(excluded))

    # Show the complete bump interval out to a measured outside BPM on either side.
    outside = np.asarray(geometry['outside_indices'], int)
    endpoints = offset[outside[valid[outside]]]
    internal = offset[np.asarray(geometry['internal_indices'], int)]
    left = max(endpoints[endpoints < 0], default=np.nanmin(internal))
    right = min(endpoints[endpoints > 0], default=np.nanmax(internal))
    local = np.flatnonzero(valid & (offset >= left) & (offset <= right))
    local = local[np.argsort(offset[local])]
    target_y, angle = observed['state'][2:4]

    ax.axhline(0, color='0.65', linewidth=.8)
    ax.axvline(0, color='0.78', linewidth=.8, linestyle=':')
    ax.plot(offset[local], delta[local], 'o--', color='C0', markersize=4,
            linewidth=1, label='Measured BPM')
    ax.plot(0, target_y, 'D', color='C1', markersize=5, label='Target estimate')
    residuals = observed.get('internal_error_xy_mm', {})
    matched = [i for i in local if names[i] in residuals]
    if matched:
        nominal = [delta[i]-residuals[names[i]][1] for i in matched]
        ax.plot(offset[matched], nominal, 's', markerfacecolor='none', color='0.35',
                markersize=6, label='Nominal at BPM')
    estimates = observed.get('other_sextupoles_y_mm', {})
    if estimates:
        offsets = {n: (centers[n]-target_s+circumference/2) % circumference-circumference/2
                   for n in estimates if n in centers}
        for backed, label, color in [(True, 'SD/SF · BPM + model', 'C2'), (False, 'SD/SF · model', '0.45')]:
            points = [n for n in offsets if (n in observed['estimate_bpm_pairs']) == backed]
            if points:
                ax.plot([offsets[n] for n in points], [estimates[n] for n in points],
                        '^', color=color, markersize=5, label=label)
        if offsets:
            peak = max(offsets, key=lambda n: abs(estimates[n]))
            ax.annotate(peak, (offsets[peak], estimates[peak]), xytext=(0, -13),
                        textcoords='offset points', ha='center', fontsize=8)
    for side in (-1, 1):
        on_side = local[side * offset[local] > 0]
        if len(on_side):
            i = on_side[np.argmin(np.abs(offset[on_side]))]
            ax.annotate(f'{names[i]}  {delta[i]*1000:+.1f} µm', (offset[i], delta[i]),
                        xytext=(side*4, 6), textcoords='offset points',
                        ha='right' if side < 0 else 'left', fontsize=8)
    ax.set_title(f"Manual bump · {target} · set {observed['amplitude_mm']:+.3f} mm"
                 f" · est. ΔY {target_y:+.3f} mm, ΔY′ {angle*1000:+.1f} µrad", fontsize=9)
    ax.set_xlabel(f'Distance from {target} center [m]', fontsize=8)
    ax.set_ylabel('ΔY [mm]', fontsize=8)
    ax.margins(x=.05, y=.24)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7, loc='best', ncol=2)
    ax.grid(axis='y', alpha=.2)
