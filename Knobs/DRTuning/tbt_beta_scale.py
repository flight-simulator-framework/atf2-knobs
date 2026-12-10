"""Transfer measured quadrupole beta to adjacent BPMs and normalize TBT amplitudes."""
import json
from pathlib import Path

import numpy as np

from .model import name as magnet_name
from .qmod_xsr import read_qmod_results
from .sr_beta import fit_sr_beta


TRANSPORT = Path(__file__).with_name('reference_rings') / 'qmod_tbt_transport.json'


def load_qm_reference(path):
    batch = read_qmod_results(path)
    transport = json.loads(TRANSPORT.read_text())
    reference = dict(method='QM', file=str(path), optics=transport['source'], optics_sha256=transport['sha256'],
                     planes={}, unavailable={})
    for i, axis in enumerate(('x', 'y')):
        if batch['sessions']:
            names = [s['name'] for s in batch['sessions']]
            betas = [s['fit']['beta_m'][i] for s in batch['sessions']]
        else:
            saved = (batch.get('sr_beta') or {}).get(axis, {})
            names, betas = saved.get('names', []), saved.get('measured_beta_m', [])
        if len(names) != len(betas) or len(names) != len(set(names)):
            raise ValueError(f'Inconsistent QM measurements in plane {axis.upper()}.')
        try:
            fit = fit_sr_beta(names, np.asarray(betas, dtype=float), transport['planes'][axis])
        except ValueError as exc:
            reference['unavailable'][axis] = str(exc)
            continue
        neighbors = {}
        for magnet in fit['names']:
            for bpm in transport['neighbors'][magnet]:
                neighbors.setdefault(bpm, []).append(magnet)
        reference['planes'][axis] = dict(
            magnets=fit['names'], measured_beta_m=fit['measured_beta_m'], twiss=fit['reference_twiss'],
            relative_residual_rms=fit['relative_residual_rms'],
            bpms={m['name']: dict(beta_m=m['beta_m'], inputs=neighbors[m['name']])
                  for m in fit['monitors'] if m['name'] in neighbors})
    if not reference['planes']:
        raise ValueError('QM calibration unavailable. ' + '; '.join(
            f'{a.upper()}: {msg}' for a, msg in reference['unavailable'].items()))
    return reference


def phase_reference(estimate, model):
    from .optics import phase_beta
    # Optics files and TBT archives can use either MBnR or dr:MBnR.
    lookup = {magnet_name(n): n for n in estimate['names']}
    planes = {axis: [dict(row, names=[lookup.get(magnet_name(n), n) for n in row['names']])
                     for row in rows] for axis, rows in model['planes'].items()}
    phases = phase_beta(estimate, dict(model, planes=planes))
    reference = dict(method='Three-BPM phase', optics=model['source'], planes={}, unavailable={})
    for axis, rows in phases['planes'].items():
        groups = {}
        for row in rows:
            if row['valid']:
                groups.setdefault(magnet_name(row['names'][0]), []).append(row)
        # Give each BPM one vote, even if the file provides several triplets per BPM.
        reference['planes'][axis] = dict(bpms={
            name: dict(beta_m=float(np.median([r['beta_m'] for r in group])),
                       inputs=[' / '.join(r['names']) for r in group]) for name, group in groups.items()})
    return reference


def calibrate_tbt(estimate, reference):
    """Fit beta [m] = scale [m/mm²] × coherent TBT amplitude [mm] squared."""
    if len({magnet_name(n) for n in estimate['names']}) != len(estimate['names']):
        raise ValueError('Duplicate BPM names after resolving DR aliases.')
    estimate['scale_reference'] = reference
    estimate['normalization'] = 'Per-plane median of reference beta / squared TBT amplitude'
    for axis, plane in estimate['planes'].items():
        sources = reference['planes'].get(axis)
        rows = []
        diagnostic = dict(references=rows)
        plane['amplitude_calibration'] = diagnostic
        plane['beta_m'] = None
        if not sources:
            diagnostic['reason'] = reference['unavailable'][axis]
            continue
        if not plane['valid']:
            diagnostic['reason'] = 'No valid TBT oscillation.'
            continue
        amp = np.asarray(plane['amplitude_mm'], dtype=float)
        valid = np.asarray(plane['valid_bpms']) & np.isfinite(amp) & (amp > 0)
        for i, name in enumerate(estimate['names']):
            bpm = sources['bpms'].get(magnet_name(name))
            if valid[i] and bpm and np.isfinite(bpm['beta_m']) and bpm['beta_m'] > 0:
                rows.append(dict(bpm=name, index=i, inputs=bpm['inputs'], beta_m=bpm['beta_m'],
                                 amplitude_mm=amp[i], scale_m_per_mm2=bpm['beta_m']/amp[i]**2))
        if len(rows) < 2:
            diagnostic['reason'] = f'{len(rows)} usable reference BPM(s), at least two required.'
            continue
        ratios = np.array([r['scale_m_per_mm2'] for r in rows])
        scale = float(np.median(ratios))
        diagnostic.update(scale_m_per_mm2=scale, std_m_per_mm2=float(np.std(ratios, ddof=1)),
                          method='median of reference beta / squared TBT amplitude')
        plane['beta_m'] = np.where(valid, amp**2 * scale, np.nan)
