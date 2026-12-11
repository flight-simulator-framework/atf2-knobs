"""Local two-direction response fit and prospective mixed-direction beam test."""
import csv
import json
import time
from pathlib import Path
from threading import Event

import numpy as np
from PyQt6.QtCore import QLockFile

from Knobs.DRCorrection.core import Cancelled, CorrectionService
from . import power_pause
from .bump_presets import _catalog, _responses
from .dr_ict import DRICT
from .fresh import AcquisitionUnavailable, XSR_MAX_REPLACEMENTS, updates
from .qm_checkpoint import prepare_destination, save_checkpoint
from .shift_package import capture_state, check_state, diagnostic, now
from .skew_diagnostics import TrialOrbitMonitor, refit_response, tune_snapshot
from .skew_targets import (COILS, DEC11_JOINT_FOUR_PM, SETPOINT_TOLERANCE_A,
                           read_skew_calibration, trial_model, vector)

STEPS = ('Baseline 1', 'Baseline 2', 'Baseline 3', 'Coupling +', 'Return 1',
         'Coupling −', 'Return 2', 'Dispersion +', 'Return 3', 'Dispersion −',
         'Return 4', 'Predict both signs', 'Mixed +', 'Return 5', 'Mixed −', 'Return 6')
COORDINATES = {'Coupling +': (1, 0), 'Coupling −': (-1, 0), 'Dispersion +': (0, 1),
               'Dispersion −': (0, -1), 'Mixed +': (.5, .5), 'Mixed −': (-.5, -.5)}
FIT_PAIRS = (('Coupling +', 'Coupling −'), ('Dispersion +', 'Dispersion −'))
OPTICS = Path(__file__).with_name('reference_rings') / 'skew_probe_optics.csv'
SINGLE = 'XSR:PROJ_V_SIGMA'


class UnsettledReadback(ValueError):
    """A trim current left tolerance during an acquisition."""


def probe_basis(anchor, limits, calibration, excluded, peak):
    """Separate nominal difference-resonance and vertical dispersion driving terms."""
    with OPTICS.open() as stream:
        source = stream.readline().strip('# \n')
        rows = {row['coil']: row for row in csv.DictReader(stream)}
    bx, by, mx, my, dx = np.array([[float(rows[n][k]) for n in COILS]
                                    for k in ('betx_m', 'bety_m', 'mux_turns', 'muy_turns', 'dx_m')])
    lo, hi = np.asarray(limits, float)
    room = np.minimum(anchor - np.maximum(lo, -10.), np.minimum(hi, 10.) - anchor)
    if room.shape != (68,) or not np.isfinite(room).all() or np.any(room < 0) or not np.isfinite(peak) or peak <= 0:
        raise ValueError('Invalid skew limits, baseline or probe amplitude.')
    gain = np.array([calibration[n[:2]] for n in COILS])
    available = (~np.isin(COILS, list(excluded))) * np.minimum(room, peak)
    c = gain * available * np.sqrt(bx*by) * np.exp(2j*np.pi*(mx-my))
    d = gain * available * dx*np.sqrt(by) * np.exp(2j*np.pi*my)
    seed = vector(trial_model(DEC11_JOINT_FOUR_PM)['half_delta_A'])
    columns = []
    for driven, suppressed in ((c, d), (d, c)):
        mat = np.stack((driven.real, driven.imag))
        other = np.stack((suppressed.real, suppressed.imag))
        projected = mat - (mat @ np.linalg.pinv(other)) @ other
        _, s, vt = np.linalg.svd(projected, full_matrices=False)
        if s[0] < 1e-12:
            raise ValueError('Too few eligible skew supplies for two independent probes.')
        direction = vt[0] / np.max(abs(vt[0])) * available
        if direction @ seed < 0:
            direction = -direction
        # Even hundredths keep both the training settings and the half-sum representable.
        columns.append(np.trunc((direction + np.sign(direction)*1e-12)/.02)*.02)
    basis = np.array(columns)
    if np.linalg.matrix_rank(basis) != 2 or np.any(np.max(abs(basis), axis=0) > room + 1e-9):
        raise ValueError('Insufficient symmetric current margin after rounding.')
    return basis, source


def response_probes(backend, matrix, fixed, excluded):
    """Choose complementary in-plane orbit patterns; reuse measured columns when available."""
    names = list(backend.bpm_names)
    candidates = {} if matrix is None else matrix['columns']
    catalog = _catalog()
    nominal = {}
    for target, preset in catalog['presets'].items():
        for j, n in enumerate(preset['actuators']):
            nominal.setdefault(n, _responses()[target][:, j])
    idx = {n:i for i,n in enumerate(catalog['bpm_names'])}
    def short(n): return n.removeprefix('dr:')
    picks = {}
    for axis, pool in enumerate((backend.hcorrectors, backend.vcorrectors)):
        columns = {}
        for n in pool:
            if n in fixed: continue
            if n in candidates:
                col = np.asarray(candidates[n]['response_mm_per_A'],float).reshape(2,len(names))[axis]
            elif short(n) in nominal:
                saved = nominal[short(n)].reshape(2,-1)[axis]
                col = np.array([saved[idx[short(b)]] if short(b) in idx else np.nan for b in names])
            else: continue
            col = np.where(np.isfinite(col) & ~np.isin(names,excluded),col,0.)
            if np.linalg.norm(col)>0: columns[n]=col
        picked = []
        for _ in range(2):
            if not columns: break
            n = max(columns, key=lambda k:np.linalg.norm(columns[k]))
            a = columns.pop(n)
            if np.linalg.norm(a) < 1.e-8: break
            picked.append(n)
            unit = a/np.linalg.norm(a)
            columns = {k:v-unit*(v@unit) for k,v in columns.items()}
        if not picked: raise ValueError('No usable enabled steerer response in '+('X','Y')[axis])
        picks['xy'[axis]] = picked
    return picks


def single_shots(backend,cancel,stage,verify,report):
    stage['shots'] = []
    stage['xsr_update_errors'] = []
    orbit = TrialOrbitMonitor(backend)
    ict = DRICT(backend,cancel)
    kept = retries = 0
    stream = None
    while kept < 10:
        if stream is None:
            stream = updates(backend.metadata,[SINGLE],10-kept+XSR_MAX_REPLACEMENTS-retries,cancel,poll_s=1.,
                             timeout_s=backend.profile.get('update_timeout_s',15.))
        try:
            sample = next(stream)[SINGLE]
        except (AcquisitionUnavailable,TimeoutError) as exc:
            stream = None
            stage['xsr_update_errors'].append(dict(time=now(),reason=str(exc)))
            retries += 1
            if retries > XSR_MAX_REPLACEMENTS: raise
            if cancel.wait(1.): raise Cancelled('XSR acquisition cancelled.')
            continue
        verify()
        stamp = float(sample['timestamp'])
        size = float(sample['value'])
        orbit.read(stamp)
        ict_stamp,charge = ict.sample()
        stage['shots'].append(dict(time=stamp,um=size,ict=charge,ict_time=ict_stamp))
        if np.isfinite(size) and size > 0:
            kept += 1
        else:
            retries += 1
            if retries > XSR_MAX_REPLACEMENTS: raise ValueError(f'{XSR_MAX_REPLACEMENTS} XSR replacements exhausted.')
        report(f'Single-shot XSR {kept}/10')
    stage['mb79r']=orbit.result(dict(timestamps=[s['time'] for s in stage['shots']]),None)
    return stage['shots']


def summarize_shots(label,stages,record,excluded):
    stage=stages[label]
    shots=stage['shots']
    raw=np.array([s['um'] for s in shots])
    valid=raw[np.isfinite(raw)&(raw>0)]
    if len(valid)!=10: raise ValueError('Ten fresh positive XSR readings required.')
    sigma=float(np.median(valid))
    stage['observables']['XSR']=sigma
    stage['times']['XSR']=float(np.median([s['time'] for s in shots if np.isfinite(s['um']) and s['um']>0]))
    stage['xsr_quartiles_um']=np.percentile(valid,[25,75])
    if 'spike_threshold_um' not in record and label=='Baseline 3':
        pool=np.array([sample['um'] for k in STEPS[:3] for sample in stages[k]['shots']])
        pool=pool[np.isfinite(pool)&(pool>0)]
        median=np.median(pool)
        record['spike_threshold_um']=median+max(.1*median,6*1.4826*np.median(abs(pool-median)))
        record['baseline_medians_um']=[stages[k]['observables']['XSR'] for k in STEPS[:3]]
        record['baseline_repeat_sd_um']=float(np.std(record['baseline_medians_um'],ddof=1))
    if 'spike_threshold_um' in record:
        for row in (list(stages.values()) if label=='Baseline 3' else [stage]):
            sizes=np.array([sample['um'] for sample in row['shots']])
            sizes=sizes[np.isfinite(sizes)&(sizes>0)]
            row['spike_fraction']=float(np.mean(sizes>record['spike_threshold_um']))
    if 'MB79R' not in {n.removeprefix('dr:') for n in excluded}:
        mb=stage['mb79r']
        stage['observables']['MB79R Y']=float(mb['mean_y_um']) if mb['count'] else np.nan
        stage['times']['MB79R Y']=stage['times']['XSR']
    return sigma


def fit_predictions(stages):
    """Signed linear slopes and additive curvature with interpolated bracketing baselines."""
    trained = [stages[k] for k in STEPS[:STEPS.index('Predict both signs')]]
    fits = {}
    for key, base in stages['Return 4']['observables'].items():
        def reading(row): return np.asarray(row['observables'][key],float)
        refs = [r for r in trained if r['coordinates']==(0,0) and key in r['observables']]
        def contrast(row):
            t = row['times'][key]
            earlier = [r for r in refs if r['times'][key] < t]
            later = [r for r in refs if r['times'][key] > t]
            if not earlier or not later:
                raise ValueError(f'No time-ordered bracketing baselines for {key}.')
            a = max(earlier,key=lambda r:r['times'][key])
            b = min(later,key=lambda r:r['times'][key])
            f = (t-a['times'][key])/(b['times'][key]-a['times'][key])
            return reading(row)-((1-f)*reading(a)+f*reading(b))
        positive, negative = (np.asarray([contrast(stages[pair[j]]) for pair in FIT_PAIRS]) for j in (0,1))
        if key != 'MB79R Y' and not np.any(np.isfinite(positive+negative).all(axis=0) & np.isfinite(base)):
            raise ValueError(f'No common valid training data for {key}.')
        fits[key] = dict(baseline=base, slope=(positive-negative)/2, quadratic=(positive+negative)/2)
    predictions = {}
    for label in ('Mixed +','Mixed −'):
        u = np.asarray(COORDINATES[label])
        predictions[label] = {k:np.asarray(f['baseline']) + u@f['slope'] + (u*u)@f['quadratic']
                              for k,f in fits.items()}
    return fits,predictions


def residuals(prediction, observed):
    result = {}
    for k, pred in prediction.items():
        diff = np.asarray(observed[k],float)-pred
        valid = np.isfinite(diff)
        result[k] = dict(difference=diff, count=int(valid.sum()),
                         rms=float(np.sqrt(np.mean(diff[valid]**2))) if valid.any() else None)
    return result


def run_validation(backend, lock_path, destination, cancel, fixed, excluded, matrix, peak, update):
    prepare_destination(destination)
    lock_path.parent.mkdir(parents=True,exist_ok=True)
    lock = QLockFile(str(lock_path)+'.lock')
    lock.setStaleLockTime(0)
    if not lock.tryLock(0): raise RuntimeError('Another 68-skew operation is running.')
    try:
        return _run(backend, lock_path, destination, cancel, fixed, excluded, matrix, peak, update)
    finally:
        lock.unlock()


def _run(b, lock_path, dest, cancel, fixed, excluded, matrix, peak, update):
    service = CorrectionService(b)
    service.cancel = cancel
    mapping = {n.removeprefix('dr:').removesuffix('$SKEW'):n for n in b.skews}
    if b.unit('skews')!='A' or len(b.skews)!=68 or set(mapping)!=set(COILS):
        raise ValueError('Expected 68 mapped skew supplies in amperes.')
    names = [mapping[n] for n in COILS]
    set_pvs = [b.mapping[n]['set'] for n in names]
    read_pvs = [b.mapping[n]['read'] for n in names]
    if len(set(set_pvs))!=68 or len(set(read_pvs))!=68: raise ValueError('Duplicate skew PV.')
    held = set()
    if lock_path.exists():
        saved = json.loads(lock_path.read_text())
        if saved['mapping']!=dict(backend=b.identity,set_pvs=set_pvs,read_pvs=read_pvs):
            raise ValueError('Saved skew PV mapping differs from this machine.')
        held.update(saved.get('excluded_coils',[]))
    held.update(k for k,n in mapping.items() if n in fixed)
    origin = capture_state(b)
    anchor = np.array([origin['skew_set_A'][n] for n in names],float)
    calibration = read_skew_calibration(b)
    basis, source = probe_basis(anchor,b.limits('skews',names),calibration,held,peak)
    steerers = response_probes(b,matrix,fixed,excluded)
    stages = {}
    record = dict(schema='dr-skew-local-validation-1',status='running',machine=b.identity,started=now(),
                  coils=COILS,set_pvs=set_pvs,read_pvs=read_pvs,origin=origin,basis_A=basis,
                  nominal_optics=source,calibration=calibration,peak_limit_A=peak,excluded_coils=sorted(held),
                  excluded_bpms=excluded,bpm_names=b.bpm_names,steerers=steerers,
                  measured_response_time=(matrix or {}).get('measured_unix_s'),stages=stages,
                  model='Local additive quadratic with no interaction term; mixed setting held out.')
    def save(): save_checkpoint(dest,record)
    baseline_read = None
    tol = float(b.profile['current_tolerance_A'])
    if not np.isfinite(tol) or tol<=0: raise ValueError('Invalid current tolerance.')
    record.update(readback_delta_tolerance_A=tol, absolute_readback_tolerance_A=max(.1,tol),
                  settle_timeout_s=max(120.,float(b.profile['readback_timeout_s'])))
    save()
    def check_optics(command):
        actual = capture_state(b)
        expected = dict(origin,skew_set_A=dict(zip(names,command)))
        check_state(b,dict(expected,skews=expected['skew_set_A']),dict(actual,skews=actual['skew_set_A']))
    def currents():
        return np.array([float(b.get(pv)) for pv in set_pvs]), np.asarray(b.read('skews',names),float)
    def check(command):
        settings,readings = currents()
        good = (np.isfinite(settings) & np.isfinite(readings) &
                (abs(settings-command)<=SETPOINT_TOLERANCE_A) &
                (abs(readings-command)<=record['absolute_readback_tolerance_A']) &
                ~((readings==0) & (abs(command)>tol)))
        if baseline_read is not None:
            good &= abs((readings-baseline_read)-(command-anchor))<=tol
        return readings,good
    def settle(command, stop, report):
        deadline = time.monotonic()+record['settle_timeout_s']
        consecutive = 0
        while True:
            if stop.is_set(): raise Cancelled('Skew validation cancelled.')
            readings,good = check(command)
            consecutive = consecutive+1 if good.all() else 0
            if consecutive>=2: return readings
            report(f'Readbacks {good.sum()}/68')
            if time.monotonic()>=deadline:
                raise TimeoutError('Skew readbacks did not settle: '+', '.join(np.array(COILS)[~good]))
            stop.wait(1.)
    def write(indices, command):
        if len(indices):
            b.write_skew_setpoints([names[i] for i in indices],command[indices],tolerance=SETPOINT_TOLERANCE_A)
    touched = np.array([],int)
    @power_pause.restoration
    def restore():
        write(touched,anchor)
        return settle(anchor,Event(),lambda msg:update('Restore',msg))
    try:
        for label in STEPS:
            service.check_cancel()
            if label=='Predict both signs':
                fits,predictions = fit_predictions(stages)
                record.update(fit=fits,predictions=predictions,predicted_at=now())
                save()  # Both signs must be durable before any held-out current is written.
                update(label,'Complete · '+', '.join(f'{k}: {v["XSR"]:.2f} µm' for k,v in predictions.items()))
                continue
            coords = COORDINATES.get(label,(0,0))
            command = anchor+np.asarray(coords)@basis
            stage = stages[label]=dict(coordinates=coords,command_A=command,observables={},times={},started=now())
            save()
            report=lambda msg:update(label,msg)
            report('Checking currents')
            if coords!=(0,0):
                check_optics(anchor)
                touched = np.flatnonzero(abs(command-anchor)>1e-8)
                write(touched,command)
            elif touched.size:
                write(touched,anchor)
            stage['read_A']=settle(command,cancel,report)
            if baseline_read is None: baseline_read = stage['read_A'].copy()
            if coords==(0,0): touched=np.array([],int)
            check_optics(command)
            def verify():
                readings,good=check(command)
                if not good.all(): raise UnsettledReadback('Skew readback left tolerance: '+', '.join(np.array(COILS)[~good]))
            stage['ict_before']=DRICT(b,cancel).good()
            for attempt in range(3):
                try:
                    shots=power_pause.stable_read(lambda: single_shots(b,cancel,stage,verify,report))
                    break
                except UnsettledReadback as exc:
                    stage.setdefault('discarded_windows',[]).append(dict(reason=str(exc),shots=stage['shots']))
                    save()
                    if attempt==2: raise
                    settle(command,cancel,report)
            sigma=summarize_shots(label,stages,record,excluded)
            stage['tunes']=tune_snapshot(b,dict(timestamps=[s['time'] for s in shots]))
            stage['ict_after']=DRICT(b,cancel).good()
            save()
            if label in ('Mixed +','Mixed −'):
                predicted=record['predictions'][label]['XSR']
                report(f'XSR {sigma:.2f} µm · predicted {predicted:.2f} · Δ {sigma-predicted:+.2f} µm')
            if coords!=(0,0) or label in ('Baseline 3','Return 4','Return 6'):
                stage['optics']={}
                probes=[(axis,n) for axis,items in steerers.items() for n in items]+[('dispersion',None)]
                for axis,n in probes:
                    verify()
                    service.check_cancel()
                    key=f'{n} → {"Y" if axis=="x" else "X"}' if n else 'Vertical dispersion'
                    report(key)
                    start=time.time()
                    data=(refit_response(service,axis,n,excluded,lambda *_:None) if n else
                          diagnostic(service,'dispersion',None,4.,excluded,lambda *_:None))
                    verify()
                    if list(data['names'])!=list(b.bpm_names): raise ValueError('BPM order changed.')
                    stage['optics'][key]=data
                    stage['observables'][key]=np.where(data['valid'],np.asarray(data['values'][0 if axis=='y' else 1],float),np.nan)
                    stage['times'][key]=(start+time.time())/2
                    save()
            verify()
            check_optics(command)
            stage['finished']=now()
            message=f'Complete · XSR {sigma:.2f} µm'
            if 'spike_fraction' in stage: message+=f' · high shots {stage["spike_fraction"]:.0%}'
            if label=='Baseline 3': message+=f' · repeat SD {record["baseline_repeat_sd_um"]:.2f} µm'
            if label.startswith('Mixed'):
                prediction=record['predictions'][label]
                stage['residuals']=residuals(prediction,stage['observables'])
                message+=f' · predicted {prediction["XSR"]:.2f} · Δ {sigma-prediction["XSR"]:+.2f} µm'
                for k,r in stage['residuals'].items():
                    if not r['count']:
                        message+=f'\n{k}: no common valid readings'
                    elif k=='MB79R Y':
                        message+=f'\nMB79R Δ {r["difference"]:+.2f} µm'
                    elif k!='XSR':
                        unit='mm/(dp/p)' if k=='Vertical dispersion' else 'mm/A'
                        message+=f'\n{k} RMS Δ {r["rms"]:.3g} {unit} ({r["count"]} BPMs)'
            save()
            update(label,message)
        record['status']='complete'
        record['finished']=now()
    except BaseException as exc:
        record.update(status='interrupted',error=str(exc))
        raise
    finally:
        try:
            if touched.size:
                record['restored_read_A']=restore()
            if stages.get('Return 6',{}).get('finished') or touched.size:
                record['restored_at']=now()
        except BaseException as exc:
            record.update(status='restore_failed',restore_error=str(exc))
            raise
        finally:
            save()
    return record
