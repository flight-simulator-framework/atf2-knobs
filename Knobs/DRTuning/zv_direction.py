"""Test a single combined ZV correction at three RF frequencies, then restore."""
from datetime import datetime, timezone
import time

import numpy as np

from Knobs.DRCorrection.assessment import changed_indices, rms
from Knobs.DRCorrection.core import Options, validate_bpm_sampling
from Knobs.DRCorrection.probe_quality import mean_variance, response_quality
from .power_pause import restoration
from .rf_blocks import ScanFrequency, momentum_span, orbit_xy
from .zv_rf_scan import eligible_zv


@restoration
def _restore(backend, names, centers):
    try:
        backend.write('correctors', names, centers)
    except Exception:
        # Batch writes can require a readable starting current. Try every
        # supply even if another readback is lost, then report any failures.
        errors = []
        for name, value in zip(names, centers):
            try:
                if hasattr(backend, 'restore_probe'):
                    backend.restore_probe('correctors', name, value)
                else:
                    backend.write('correctors', [name], [value])
            except Exception as exc:
                errors.append(f'{name}: {exc}')
        if errors:
            raise RuntimeError('ZV restoration FAILED: ' + ', '.join(errors))


def _signal(orbit, dp):
    return np.vstack(((orbit[2]-orbit[1])/dp, orbit[0]))


def _fit(data, blocks, scale, dp, opt):
    # Each block contains baseline, minus, plus and restored measurements.
    values = np.array([[orbit_xy(f) for f in block] for block in blocks])
    var = np.array([[mean_variance(f,'y') for f in block] for block in blocks])
    common = np.logical_and.reduce([f['valid'] for block in blocks for f in block])
    valid = common & np.asarray(data['valid'],bool)
    arc, cod = np.asarray(data['fit_bpm_regions'],bool) & valid
    if not arc.any() or (opt.orbit_weight and np.any(np.asarray(data['fit_bpm_regions'][1],bool) & data['valid']) and not cod.any()):
        raise ValueError('No common valid BPMs for direction verification')
    baseline = _signal((values[:,0]+values[:,3])/2,dp)
    drift = _signal(values[:,3]-values[:,0],dp)
    # Use actual acquisition times, including retries, for linear drift removal.
    fractions = []
    for block in blocks:
        t = np.array([f['time_s'] for f in block])
        fractions.append((t[2]-t[1])/(t[3]-t[0]))
    frac = np.array(fractions)[:,None,None]
    slope = (values[:,2]-values[:,1]-frac*(values[:,3]-values[:,0]))/(2*scale)
    response = _signal(slope,dp)
    variance = (var[:,1]+var[:,2]+frac[:,0]**2*(var[:,0]+var[:,3]))/(2*scale)**2
    sem = np.sqrt(variance[1]+variance[2])/abs(dp)
    quality = response_quality(rms(response[1,arc]),rms(sem[arc]),opt.zv_mode_min_snr or 1.)
    delta = np.asarray(data['delta'],float)
    model = (np.asarray(data['full_response'],float)@delta).reshape(4,-1)
    m, y = model[1,arc], response[1,arc]
    norm = np.linalg.norm(m)*np.linalg.norm(y)
    target = np.asarray(data['target'],float).copy()
    target[1] = baseline[3]
    err = baseline[1,arc]-target[0,arc]
    weighted = np.r_[opt.dispersion_weight*y, opt.orbit_weight*response[3,cod]]
    denom = weighted@weighted
    gradient = opt.dispersion_weight**2*(err@y)
    if data.get('constraints') is not None:
        constraints=data['constraints']
        change=np.asarray(constraints['matrix'],float)@delta
        weight=float(constraints['weight'])**2
        gradient += weight*(change@constraints['residual'])
        denom += weight*(change@change)
    gain = -gradient/denom if denom else 0.
    if not np.isfinite(gain):
        raise ValueError('Invalid measured gain')
    reason = ''
    if not quality['usable']:
        reason = 'Direction S/N too low'
    elif gain <= 0 or rms(err+min(scale,gain)*y) >= rms(err):
        reason = 'No predicted improvement in the proposed direction'
    applied_gain = 0. if reason else min(scale,gain)
    predicted = baseline + applied_gain*response
    stamp = datetime.now(timezone.utc).isoformat()
    check = dict(measured_at=stamp, original_delta_A=delta, probe_scale=scale, raw_gain=gain,
                 gain=applied_gain, reason=reason, quality=quality, model_response=model,
                 measured_response=response, dispersion_sem=sem, arc_bpms=np.asarray(data['names'])[arc].tolist(),
                 cosine=float(m@y/norm) if norm else None, mismatch_rms_mm=rms(y-m),
                 model_rms_mm=rms(m), return_drift_rms_mm=rms(drift[1,arc]),
                 before_rms_mm=rms(err), predicted_rms_mm=rms(err+applied_gain*y),
                 blocks=blocks)
    result = dict(data, direction_check=check, delta=applied_gain*delta, target=target,
                  measured=baseline[[1,3]], full_measured=baseline, full_predicted=predicted,
                  predicted=predicted[[1,3]], fitted=target+baseline[[1,3]]-predicted[[1,3]],
                  full_fitted=baseline-predicted, baseline_measured_at=stamp,
                  baseline_orbit_measurements=[block[0] for block in blocks], baseline_valid=common,
                  valid=valid, acquisition_valid=np.asarray(data['acquisition_valid'],bool)&common,
                  response_valid=data.get('response_valid',data['acquisition_valid']))
    if data.get('constraints') is not None:
        result['constraints']=dict(constraints,predicted_change=applied_gain*change)
    return result


def verify_direction(service, data, progress):
    """Measure only. A subsequent explicit Apply is required to keep a change."""
    b = service.backend
    opt = Options(**data['options'])
    validate_bpm_sampling(opt)
    if (data['mode']!='dispersion' or opt.plane!='y' or opt.response_source!='measured'
            or data['backend_id']!=b.identity or data.get('applied') or data.get('direction_check')
            or data.get('set_blocked_reason') or data['kind']!='correctors'
            or data['actuator_unit']!='A' or list(data['names'])!=list(b.bpm_names)
            or not (data.get('rftrack_candidates') or data.get('full_zv_candidates'))
            or 'fit_bpm_regions' not in data or opt.bpm_samples<2 or opt.dispersion_weight<=0):
        raise ValueError('Recalculate a measured vertical dispersion proposal before testing')
    service.check_cancel()
    b.validate_mode('dispersion')
    ignored = data.get('ignored_readbacks')
    def snapshot():
        return b.snapshot(excluded=ignored) if ignored else b.snapshot()
    def check_selection():
        service.check_cancel()
        service.sync_dispersion_selection('dispersion',opt)
        if set(opt.excluded_bpms)!=set(data['options']['excluded_bpms']):
            raise ValueError('BPM selection changed. Recalculate the direction.')
    check_selection()
    if not b.same_settings(snapshot(),data['baseline']):
        raise ValueError('Settings changed since CALC. Recalculate the direction.')
    if data.get('model_settings'):
        from .model import verify_inputs
        verify_inputs(b,data['model_settings'])
    idx = changed_indices(data)
    names = [data['actuators'][i] for i in idx]
    if not names or len(names)!=len(set(names)) or any(
            not eligible_zv(n) or n not in b.vcorrectors or n in opt.fixed_actuators for n in names):
        raise ValueError('No valid ZV direction to test')
    center = np.asarray(data['centers'],float)[idx]
    delta = np.asarray(data['delta'],float)[idx]
    lo,hi = np.asarray(b.limits('correctors',names),float)
    if not np.array_equal(center,[data['baseline']['correctors'][n] for n in names]):
        raise ValueError('ZV centers differ from proposal baseline')
    margin = np.minimum(np.minimum(hi-center,center-lo),opt.step_A)
    if not np.isfinite([lo,hi]).all() or not np.isfinite(margin).all() or np.any(margin<=0):
        raise ValueError('No symmetric ZV margin. Exclude the limiting ZV and recalculate.')
    scale = min(1.,float(np.min(margin/abs(delta))))
    half = opt.frequency_change_khz*500.
    if not np.isfinite([half,opt.momentum_compaction]).all() or min(half,opt.momentum_compaction)<=0:
        raise ValueError('Invalid RF span or momentum compaction')
    rf = ScanFrequency(b)
    b.validate_frequency_targets([rf.origin-half,rf.origin+half])
    service.orbit_measurements = []
    blocks = []
    required = np.asarray(data['valid'],bool).copy()
    tolerance = (getattr(b,'profile',None) or {}).get('current_tolerance_A',1.e-8)
    def sample(label,gain):
        check_selection()
        progress(int((len(blocks)*4+len(block))*100/12), f'RF {offset/1000:+g} kHz · {label}')
        t0=time.monotonic()
        service._checked_orbit(opt,required,'dispersion')
        frame=service.orbit_measurements[-1]
        actual=np.asarray(b.read('correctors',names),float)
        if not np.isfinite(actual).all() or np.any(abs(actual-center-gain*delta)>tolerance+1.e-12):
            raise ValueError('ZV readbacks changed during direction measurement')
        frame.update(role=label, gain=gain, currents_A=actual, magnets=names,
                     rf_offset_hz=rf.target, time_s=(t0+time.monotonic())/2)
        block.append(frame)
        check_selection()
        if not np.any(required & frame['valid'] & data['fit_bpm_regions'][0]):
            raise ValueError('No valid arc BPM during ZV direction measurement')
    try:
        for offset in (0.,-half,half):
            check_selection()
            rf.move(rf.origin+offset)
            block=[]
            sample('Baseline',0.)
            try:
                for gain in (-scale,scale):
                    check_selection()
                    b.write('correctors',names,center+gain*delta)
                    sample(f'ZV direction × {gain:+.3f}',gain)
            finally:
                _restore(b,names,center)
            sample('Return to baseline',0.)
            span=block[2]['currents_A']-block[1]['currents_A']
            if np.linalg.norm(span-2*scale*delta) > .1*np.linalg.norm(2*scale*delta):
                raise ValueError('ZV readbacks do not resolve the requested direction')
            blocks.append(block)
    finally:
        rf.restore()
    if not b.same_settings(snapshot(),data['baseline']):
        raise ValueError('Settings differ after restoring ZV direction test')
    check_selection()
    result=_fit(data,blocks,scale,momentum_span(opt,b),opt)
    check_selection()
    progress(100,'Direction measured · original currents and RF restored')
    return result
