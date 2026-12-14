"""Turn1024 ALLDATA and DRTuning session import, without EPICS access."""
from hashlib import sha256
from datetime import datetime, timedelta, timezone
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np
from Knobs.DRCorrection.tbt import waveform_arrays


JST = timezone(timedelta(hours=9))


def waveform_stamp(wave):
    """Prefer recorded waveform time over the time an operator clicks Save."""
    source = re.match(r'^(\d{8}_\d{6})_TBT_ALLDATA', str(wave.get('source','')), re.I)
    if source:
        return source.group(1)
    stamps = [item.get('timestamp') for item in wave.get('waveform_evidence',{}).values()]
    stamps = [v for v in stamps if isinstance(v,(int,float)) and np.isfinite(v) and v>0]
    if stamps:
        return datetime.fromtimestamp(max(stamps),JST).strftime('%Y%m%d_%H%M%S_%f')
    received = wave.get('received_at')
    when = datetime.fromisoformat(received).astimezone(JST) if received else datetime.now(JST)
    return when.strftime('%Y%m%d_%H%M%S_%f')


def bundle_stem(root, wave):
    base = 'tbt_' + waveform_stamp(wave)
    stem = base
    n = 1
    while any((Path(root)/(stem+suffix)).exists() for suffix in ('.json','.npz','.png','.pdf','_phase_beta.json')):
        n += 1
        stem = f'{base}_{n:02d}'
    return stem


def load_waveform(path):
    path = Path(path)
    raw = path.read_bytes()
    if path.suffix.lower() == '.json':
        data = json.loads(raw)
        wave = data.get('waveform', data.get('measurement', data))
        if not isinstance(wave, dict):
            raise ValueError(data.get('error') or 'No waveform in this session')
        waveform_arrays(wave)
        return wave

    # The separate X/Y/Wint files can have shifted headers. Only the combined
    # export identifies the 96 triples unambiguously.
    header = raw.split(b'\n', 1)[0].decode('utf-8-sig').lower().split()
    expected = [f'bpm{i:02d}_{key}' for i in range(1,97) for key in ('x','y','wint')]
    if header != expected:
        raise ValueError('Select Turn1024 ALLDATA with ordered bpm01_x, bpm01_y, bpm01_wint through bpm96_wint.')
    match = re.search(r'_sTurn(\d+)_(\d+)turn', path.name, re.I)
    start, count = map(int, match.groups()) if match else (1,1024)
    if start < 1 or not 16 <= count <= 1024:
        raise ValueError('Invalid first turn or turn count in ALLDATA filename')
    values = np.loadtxt(BytesIO(raw), skiprows=1, ndmin=2)
    if values.shape[1] != len(header):
        raise ValueError('Expected 96 BPM triples per turn')
    rows = len(values)
    if rows == count+1 and count == 1024:
        # Historical exporter loops through index 1024 of a 1024-element row.
        if not np.array_equal(values[-1,:-3], values[0,3:], equal_nan=True):
            raise ValueError('Unexpected extra row in Turn1024 ALLDATA')
        values = values[:count]
    elif rows != count:
        raise ValueError(f'Expected {count} turns in ALLDATA, found {rows}')
    x,y,w = values.reshape(count,96,3).transpose(2,0,1)
    valid = (np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w>0)
             & (abs(x)<999990) & (abs(y)<999990))
    if not valid.any():
        raise ValueError('No valid BPM samples in ALLDATA')
    return dict(names=[f'MB{i}R' for i in range(1,97)],turns=list(range(start,start+count)),
                x=x*.001,y=y*.001,tmit=w,valid=valid,position_unit='mm',bpm_noise_rms_mm=.005,
                source=path.name,source_sha256=sha256(raw).hexdigest(),dropped_trailing_rows=rows-count,
                absolute_turns_known=bool(match),orbit_regime='Turn1024 ALLDATA',
                equilibrium_validated=False,fresh_acquisition=False,same_shot_verified=False)
