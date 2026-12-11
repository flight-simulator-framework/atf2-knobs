"""Discover completed five-point measurements and their original current excursions."""
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np


def measured_range(record, source, backend_id, path=None):
    """Accept only a restored, plottable five-point scan from the active machine."""
    try:
        if (record['schema'] != 'dr-qmod-1' or record['source'] != source
                or record.get('backend_id', backend_id) != backend_id or record['restored'] is not True):
            return None
        if 'backend_id' not in record and source == 'EPICS — configured machine' and backend_id != 'epics:ATF_DR':
            return None
        rows = record['rows']
        if len(rows) != 5 or not all(r.get('used', True) for r in rows):
            return None
        currents = [r['current_A'] for r in rows]
        targets = [r.get('target_A', r['current_A']) for r in rows]
        strengths = [r['k1l'] for r in rows]
        if len(set(currents)) != 5 or len(set(targets)) != 5 or np.ptp(strengths) <= 0:
            return None
        fit = record['fit']
        pairs = [r['tunes'] for r in rows] + [fit[k] for k in ('beta_m', 'slope', 'intercept_at_mean')]
        if np.shape(pairs) != (8, 2) or not np.isfinite(pairs).all():
            return None
        origin = record['origin_A']
        if not np.isfinite([origin, fit['mean_k1l'], *currents, *targets, *strengths]).all():
            return None
        errors = fit.get('beta_error_m')
        if errors is not None and (len(errors) != 2 or not all(e is None or np.isfinite(e) for e in errors)):
            return None
        stamps = [t for r in rows for t in r.get('measurement', {}).get('timestamps', ())
                  if t is not None and np.isfinite(t) and t > 0]
        stamp = max(stamps, default=record.get('completed_at'))
        if stamp is None or not np.isfinite(stamp) or stamp <= 0:
            return None
        datetime.fromtimestamp(stamp, timezone.utc)
        return dict(measured_at=float(stamp), origin_A=float(origin),
                    targets_A=[float(min(targets)), float(max(targets))],
                    file=str(path) if path else '')
    except (AttributeError, KeyError, TypeError, ValueError, OSError, OverflowError):
        return None


def latest_measurements(roots, names, source, backend_id):
    """Read native scan archives, including completed magnets in interrupted batches."""
    latest = {}
    directories = set()
    for root in roots:
        root = Path(root)
        directories.add(root)
        directories.update(root.glob('[0-9][0-9][0-9][0-9]'))
    files = {path for directory in directories for pattern in ('qmod_*.json', '*_qmod.json')
             for path in directory.glob(pattern)}
    for path in sorted(files):
        try:
            data = json.loads(path.read_bytes())
        except (OSError, ValueError):
            continue
        if isinstance(data, list):
            records = data
        elif isinstance(data, dict) and data.get('schema') == 'dr-qmod-xsr-1':
            records = data.get('sessions')
        else:
            records = [data]
        if not isinstance(records, list):
            continue
        for record in records:
            if not isinstance(record, dict) or not isinstance(record.get('name'), str) or record['name'] not in names:
                continue
            name = record['name']
            seed = measured_range(record, source, backend_id, path)
            if seed and (name not in latest or seed['measured_at'] > latest[name][1]['measured_at']):
                latest[name] = record, seed
    return latest
