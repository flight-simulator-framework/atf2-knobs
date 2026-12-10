"""Read-only XSR probe selection and finite-ensemble inference for ATF DR."""
from datetime import datetime, timezone
import hashlib
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.special import logsumexp

COILS = ('SF1R.1', 'SF1R.32')
GRID = Path(__file__).with_name('reference_rings')/'beamtime_ensemble.npz'
SCHEMA = 'dr-xsr-ensemble-1'


def pair(value, label):
    result = np.asarray(value, float)
    if result.shape != (2,) or not np.isfinite(result).all():
        raise ValueError(f'{label}: enter two finite currents.')
    return result


def read_snapshot(backend):
    names = []
    for coil in COILS:
        found = [n for n in backend.skews if n.removeprefix('dr:').removesuffix('$SKEW') == coil]
        if len(found) != 1:
            raise ValueError(f'Skew supply mapping: {coil}')
        names.append(found[0])
    currents = pair(backend.read('skews', names), 'Readbacks')
    lo, hi = (pair(x, 'Limits') for x in backend.limits('skews', names))
    gain = float(backend.get('SAD:SKEWCOR_SFCALIB'))
    if not np.isfinite(gain) or not gain or np.any(lo >= hi) or np.any((currents < lo)|(currents > hi)):
        raise ValueError('Invalid current readback, limit or SF calibration.')
    return dict(origin_A=currents.tolist(), limits_A=[lo.tolist(), hi.tolist()], gain=gain)


class BeamtimeEnsemble:
    def __init__(self):
        self.digest = hashlib.sha256(GRID.read_bytes()).hexdigest()
        with np.load(GRID, allow_pickle=False) as grid:
            self.ids = grid['ids']
            self.top = np.isin(self.ids, grid['top_ids'])
            self.axis = grid['field_per_m']
            self.reference = str(grid['reference'])
            if tuple(grid['coils']) != COILS or len(set(self.ids)) != 67 or self.top.sum() != 10:
                raise ValueError('Unexpected candidate grid.')
            values = np.stack([grid['xsr_um'],grid['mode_pm']],axis=-1).transpose(1,2,0,3)
            if not np.isfinite(values).all():
                raise ValueError('Incomplete ensemble grid.')
        self.interpolate = RegularGridInterpolator((self.axis,self.axis),values)

    def session(self, backend, gain=-.0025, origin_A=None, limits_A=None):
        return dict(schema=SCHEMA, grid_sha256=self.digest, reference=self.reference,
                    backend=backend, gain=gain, origin_A=origin_A, limits_A=limits_A,
                    created=datetime.now(timezone.utc).isoformat(), observations=[])

    def bounds(self, run):
        gain = float(run['gain'])
        if not np.isfinite(gain) or gain == 0:
            raise ValueError('SF calibration must be finite and nonzero.')
        limits = np.sort(self.axis[[0,-1]]/gain)
        lo, hi = np.full(2,limits[0]), np.full(2,limits[1])
        if run['origin_A'] is not None:
            start = pair(run['origin_A'],'Session origin')
        if run['limits_A'] is not None:
            if run['origin_A'] is None:
                raise ValueError('Current limits require absolute starting currents.')
            low, high = (pair(x,'Supply limits') for x in run['limits_A'])
            if np.any(low >= high) or np.any(start < low) or np.any(start > high):
                raise ValueError('Session origin is outside the supply limits.')
            lo, hi = np.maximum(lo,low-start),np.minimum(hi,high-start)
        return lo, hi

    def predict(self, run, offsets):
        points = np.asarray(offsets,float)
        lo, hi = self.bounds(run)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all() or np.any(points<lo-1e-9) or np.any(points>hi+1e-9):
            raise ValueError('Current change exceeds the model or supply range.')
        return self.interpolate(np.clip(points*run['gain'],self.axis[0],self.axis[-1]))

    def posterior(self, run):
        if run['schema'] != SCHEMA or run['grid_sha256'] != self.digest:
            raise ValueError('The saved model ensemble differs from the current ensemble.')
        self.bounds(run)
        logw = np.full(len(self.ids), -np.log(len(self.ids)))
        checks = []
        for obs in run['observations']:
            a,b = obs['points']
            predicted = np.diff(self.predict(run,[a['offset_A'],b['offset_A']])[:,:,0],axis=0)[0]
            if np.array_equal(a['offset_A'],b['offset_A']):
                raise ValueError('The two current settings are identical.')
            widths = np.array([a['xsr_um'],b['xsr_um']],float)
            sigma = float(obs['contrast_uncertainty_um'])
            if not np.isfinite([*widths,sigma]).all() or min(*widths,sigma)<=0:
                raise ValueError('Enter positive values for XSR size and contrast uncertainty.')
            observed = widths[1]-widths[0]
            weight = np.exp(logw)
            mean = float(weight@predicted)
            error = observed-predicted
            # A Student-t likelihood (4 degrees of freedom) limits the influence of outliers.
            # The user supplies the scale of one independent difference, including drift.
            if not obs.get('holdout',False):
                logw -= 2.5*np.log1p((error/sigma)**2/4)
                logw -= logsumexp(logw)
            checks.append(dict(measured_um=float(observed), prior_prediction_um=mean,
                               equal_weight_prediction_um=float(np.mean(predicted)),
                               residual_um=float(observed-mean),outside=bool(np.min(abs(error))>3*sigma)))
        return np.exp(logw),checks

    def probes(self, run, weights, center, half_step, sigma):
        center = pair(center,'Probe center')
        baseline = self.predict(run,[center])[0]
        if not np.isfinite([half_step,sigma]).all() or min(half_step,sigma)<=0:
            raise ValueError('Probe amplitude and uncertainty must be positive.')
        lo,hi = self.bounds(run)
        results = []
        for axis,coil in enumerate(COILS):
            pts = np.tile(center,(2,1))
            pts[:,axis] = np.clip(center[axis]+np.array([-half_step,half_step]),lo[axis],hi[axis])
            if np.isclose(pts[0,axis],pts[1,axis]):
                continue
            predicted = self.predict(run,pts)
            contrast = predicted[1,:,0]-predicted[0,:,0]
            mean = weights@contrast
            spread = np.sqrt(weights@(contrast-mean)**2)
            delta = predicted-baseline
            best = int(np.argmin(delta[:,:,0]@weights))
            results.append(dict(coil=coil,points=pts.tolist(),mean_um=float(mean),
                                spread_um=float(spread),separation=float(spread/sigma),
                                top_median_um=float(np.median(contrast[self.top])),
                                others_median_um=float(np.median(contrast[~self.top])),
                                best=best,expected_xsr_change_um=float(weights@delta[best,:,0]),
                                expected_mode_change_pm=float(weights@delta[best,:,1]),
                                probability_narrower=float(weights@(delta[best,:,0]<0))))
        return results
