"""Local, read-only comparison of two archived ATF damping-ring models."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.interpolate import RegularGridInterpolator

DATA = Path(__file__).with_name('reference_rings')
MODELS = ('anchored', 'refit')
COILS = ('SF1R.24', 'SD1R.8')
UNIT = 1e-3  # User-facing coordinates are in 10^-3 m^-1.
AXIS = np.linspace(-1., 1., 9)


def reference():
    return json.loads((DATA/'reference.json').read_text())


def grid_predictors():
    values = {name: np.full((9, 9, 2), np.nan) for name in MODELS}
    with (DATA/'skew_grid.csv').open() as stream:
        for row in csv.DictReader(stream):
            i, j = [int(np.round((float(row[k])/UNIT+1)*4)) for k in ('sf_k1l','sd_k1l')]
            values[row['model']][i, j] = [float(row['emittance_pm']), float(row['xsr_um'])]
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError('Incomplete reference grid')
    return {name: RegularGridInterpolator((AXIS, AXIS), v) for name,v in values.items()}


def tracking_predictors():
    import at
    ref = reference()
    predict = {}
    for name in MODELS:
        model = ref['models'][name]
        raw = (DATA/model['file']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != model['file_sha256']:
            raise ValueError(f'Invalid {name} lattice checksum')
        with TemporaryDirectory() as folder:
            path = Path(folder)/'ring.json'
            path.write_bytes(gzip.decompress(raw))
            ring = at.load_json(path)
        sr = ref['source_refpt']
        if ring[sr].FamName != ref['source']:
            raise ValueError('Incorrect XSR source in reference lattice')
        coils = [next(e for e in ring if e.FamName == n+'$SKEW') for n in COILS]

        def evaluate(point, ring=ring, coils=coils, sr=sr):
            for e, strength in zip(coils, point, strict=True):
                e.PolynomA[1] = -strength * UNIT
            orbit, _ = ring.find_orbit6()
            _, modes, local = ring.ohmi_envelope(refpts=[sr], orbit=orbit)
            emit = modes.mode_emittances
            if not 0 < emit[1] < min(emit[0], emit[2]):
                raise ValueError('Ambiguous vertical-like eigenmode')
            return np.array([emit[1]*1e12, np.sqrt(local[0].r66[2,2])*1e6])
        predict[name] = evaluate
    return predict


def live_snapshot(backend):
    if not backend.identity.startswith('epics:'):
        raise ValueError('Current snapshot requires the machine interface')
    names = []
    for coil in COILS:
        matches = [n for n in backend.skews if n.removeprefix('dr:').removesuffix('$SKEW') == coil]
        if len(matches) != 1:
            raise ValueError('Missing or ambiguous skew power supply: '+coil)
        names.append(matches[0])
    currents = np.asarray(backend.read('skews',names), float)
    lo,hi = map(np.asarray,backend.limits('skews',names))
    scale = np.array([float(backend.get('SAD:SKEWCOR_'+n[:2]+'CALIB')) for n in COILS])
    original = np.array([reference()['reference_current_A'][n] for n in COILS])
    if (not np.isfinite([*currents,*scale,*lo,*hi]).all() or (scale==0).any() or
            (lo>=hi).any() or (currents<lo).any() or (currents>hi).any()):
        raise ValueError('Invalid trim current, calibration, or limits')
    return dict(center=((currents-original)*scale/UNIT).tolist(), currents=currents.tolist(),
                limits=[lo.tolist(),hi.tolist()], scale=scale.tolist())


def recommend(center=(0.,0.), step=.5, engine='grid', snapshot=None, cancel=lambda: None):
    """Scan bounded single-coil and pair probes; minimize the worst model's fractional change."""
    center = np.asarray(center,float)
    if center.shape != (2,) or not np.isfinite(center).all() or np.any(abs(center)>1):
        raise ValueError('Two model offsets must lie within ±1 × 10^-3 m^-1 of the reference')
    if not np.isfinite(step) or not 0 < step <= 1:
        raise ValueError('Choose a probe step above zero and at most 1 × 10^-3 m^-1')
    if engine not in ('grid','tracking'):
        raise ValueError('Unknown candidate engine')
    if snapshot and not np.allclose(center,snapshot['center'],atol=1e-9,rtol=0):
        raise ValueError('Current snapshot and model center differ')
    predictors = grid_predictors() if engine=='grid' else tracking_predictors()
    def observe(point):
        cancel()
        values = np.array([predictors[n](point).reshape(2) for n in MODELS])
        if not np.isfinite(values).all() or np.min(values)<=0:
            raise ValueError('Invalid predicted beam equilibrium')
        return values
    baseline = observe(center)
    rows = []
    for a in (-1,0,1):
        for b in (-1,0,1):
            if a==b==0:
                continue
            delta = step*np.array([a,b])
            point = center+delta
            if np.any(abs(point)>1+1e-12):
                continue
            da = None
            if snapshot:
                da = UNIT*delta/np.array(snapshot['scale'])
                target = snapshot['currents']+da
                lo,hi = snapshot['limits']
                if np.any(target<lo) or np.any(target>hi):
                    continue
            values = observe(np.clip(point,-1,1))
            frac = values[:,0]/baseline[:,0]-1.
            rows.append(dict(delta=delta.tolist(), delta_A=None if da is None else da.tolist(),
                             fractions=frac.tolist(), delta_xsr=(values[:,1]-baseline[:,1]).tolist(),
                             absolute=values.tolist(), worst=float(max(frac))))
    rows.sort(key=lambda r:(r['worst'], sum(v!=0 for v in r['delta'])))
    return dict(engine=engine,center=center.tolist(),baseline=baseline.tolist(),rows=rows,snapshot=snapshot)
