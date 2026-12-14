"""Uncertainty of a vertical response matrix, independent of the fit BPM mask."""
import numpy as np

from Knobs.DRCorrection.core import Options
from Knobs.DRCorrection.probe_quality import mean_variance, wider_probe
from .rf_blocks import probe_noise


def initial_widths(matrix, options):
    """Seed only from successful probes of the selected, machine-matched matrix."""
    seeds = {}
    if not matrix or not options.adaptive_probe:
        return seeds
    for record in matrix.get('probe_history', ()):
        if not record.get('used_for_response'):
            continue
        name = record['magnet']
        width = record.get('amplitude')
        if name not in matrix['actuators'] or not isinstance(width, (int, float)) or not 0 < width < np.inf:
            continue
        quality = record.get('quality') or {}
        snr = quality.get('snr')
        if isinstance(snr, (float, int)) and 0 < snr < options.dispersion_target_snr:
            width = wider_probe(width, dict(snr=snr, target_snr=options.dispersion_target_snr),
                                options.adaptive_max_probe)
        seeds[name] = min(width, options.adaptive_max_probe)
    return seeds


def attach_noise(data, backend):
    """Store one SEM per matrix entry. Also recover it from older grouped scans."""
    if 'zv_response_sem' in data or not data.get('rf_blocks') or not data.get('orbit_measurements'):
        return
    opt = Options(**data.get('acquisition_options', data['options']))
    if opt.bpm_samples < 2 or not data.get('probe_history'):
        return
    frames = data['orbit_measurements']
    if any('stdy' not in frame or 'nshots' not in frame for frame in frames):
        return
    rounds = {r['magnet']: r['pair'] for r in data['probe_history'] if r['used_for_response']}
    if not set(data['actuators']) <= rounds.keys():
        return
    columns = []
    for n in data['actuators']:
        blocks = data['rf_blocks'][rounds[n]-1]
        pair = blocks[0]['pairs'][n]
        span = np.diff(pair['readbacks'])[0]
        if span <= 0:
            raise ValueError(f'Invalid nominal current span for {n}')
        cod = np.sqrt(sum(mean_variance(frames[i], 'y') for i in pair['indices'])) / span
        columns.append(np.r_[probe_noise(frames, blocks, n, opt, backend, 'y'), cod])
    data['zv_response_sem'] = np.column_stack(columns)
