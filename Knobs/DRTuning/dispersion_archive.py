"""Store a standalone dispersion measurement separately from response matrices."""
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from .qm_checkpoint import prepare_destination, save_checkpoint


def measure_and_archive(reader, options, plane, directory, measure):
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
        observation = measure()
        record.update(observation, status='complete', options=asdict(options))
        save_checkpoint(path, record)
    except Exception as exc:
        if record['frames']:
            record.update(status='interrupted', error=str(exc))
            save_checkpoint(path, record)
        raise
    finally:
        reader.dispersion_point_saved = previous
    return observation, path
