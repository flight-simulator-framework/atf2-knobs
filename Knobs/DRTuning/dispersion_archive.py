"""Store a standalone dispersion measurement separately from response matrices."""
from dataclasses import asdict
from datetime import datetime
from math import isclose
from pathlib import Path
from uuid import uuid4

from Knobs.DRCorrection.core import Cancelled
from .qm_checkpoint import SaveAndEnd, prepare_destination, save_checkpoint


def _same_rf_state(baseline, current, tolerance):
    if isinstance(baseline, dict):
        if not isinstance(current, dict) or baseline.keys() != current.keys():
            return False
        if any(current[key] != value for key, value in baseline.items() if key != 'read_hz'):
            return False
        if 'read_hz' not in baseline:
            return True
        baseline, current = baseline['read_hz'], current['read_hz']
    return isclose(baseline, current, rel_tol=0, abs_tol=tolerance)


def measure_and_archive(reader, options, plane, directory, measure, *, on_trouble=None):
    stamp = datetime.now().astimezone()
    path = Path(directory) / f'dispersion_measurement_{plane}_{stamp:%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}.json'
    prepare_destination(path)
    record = dict(schema='dr-dispersion-measurement-1', plane=plane, backend_id=reader.backend.identity,
                  started_at=stamp.isoformat(), options=asdict(options), names=list(reader.backend.bpm_names),
                  positions_m=reader.backend.positions_m, status='measuring', frames=[])
    def save_point(frame):
        record['frames'].append(frame)
        save_checkpoint(path, record)
    previous = getattr(reader, 'dispersion_point_saved', None)
    reader.dispersion_point_saved = save_point
    try:
        baseline = None
        while True:
            try:
                if on_trouble is not None:
                    current = reader.backend.frequency_state()
                    if baseline is None:
                        baseline = current
                    else:
                        tolerance = getattr(reader.backend, 'profile', {}).get('rf', {}).get('tolerance_hz', 0.)
                        if not _same_rf_state(baseline, current, tolerance):
                            raise ValueError('RF state differs from the pre-measurement baseline.')
                observation=measure()
                break
            except Cancelled:
                raise
            except (ValueError,RuntimeError,OSError) as exc:
                if on_trouble is None:raise
                record.update(status='paused',error=str(exc))
                save_checkpoint(path,record)
                on_trouble(f'{plane} dispersion: {exc}  |  Saved: {path}')
                record.setdefault('interrupted_attempts',[]).append(dict(error=str(exc),frames=record['frames']))
                record.update(status='measuring',frames=[])
                record.pop('error',None)
        record.update(observation, status='complete', options=asdict(options))
        save_checkpoint(path, record)
    except Exception as exc:
        if record['frames'] or on_trouble:
            record.update(status='saved_and_ended' if isinstance(exc,SaveAndEnd) else 'interrupted', error=str(exc))
            save_checkpoint(path, record)
        raise
    finally:
        reader.dispersion_point_saved = previous
    return observation, path
