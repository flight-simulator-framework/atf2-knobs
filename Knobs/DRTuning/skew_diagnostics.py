"""Paired measurements for the December skew model at reproducible current settings."""
import numpy as np

from Knobs.DRCorrection.core import Cancelled, CorrectionService, Options
from .power_pause import restoration
from .qm_checkpoint import SaveAndEnd,save_checkpoint
from .qmod_xsr import run_batch
from .dr_ict import DRICT, DRICTTrip
from .shift_package import capture_state, check_state, diagnostic, diagnostic_change, now
from .skew_targets import COILS, DEC11_JOINT_FOUR_PM, DEC11_HALF_DIAGNOSTICS, LEGACY_TRIAL, SETPOINT_TOLERANCE_A, operate, predicted_xsr, replay_value, stage_delta, trial_model, vector

STAGES = ('A', 'B', 'A2')
REFIT_SCOPE = 'dec11-half-repeat'
REFIT_STAGES = tuple(f'{cycle}.{stage}' for cycle in (1, 2) for stage in STAGES)
REFIT_ITEMS = ('state', 'xsr', 'cod', 'x', 'y')
RETURN_ITEMS = ('state', 'xsr', 'charge', 'cod', 'tunes')
DIAGNOSTIC_SCOPES = {
    'core': RETURN_ITEMS,
    'coupling': RETURN_ITEMS + ('x', 'y'),
    'full': RETURN_ITEMS + ('x','y','dispersion'),
}
ITEMS = (*DIAGNOSTIC_SCOPES['full'], 'beta')


def diagnostic_steps(scope, include_beta=False):
    if scope == REFIT_SCOPE:
        return [(stage, key) for stage in REFIT_STAGES for key in REFIT_ITEMS]
    selected = DIAGNOSTIC_SCOPES[scope]
    steps=[]
    for stage in STAGES:
        steps.extend((stage,key) for key in (RETURN_ITEMS if stage=='A2' else selected))
        if stage=='A' and include_beta:steps.append((stage,'beta'))
    return steps

LABELS = dict(state='Magnet settings, readbacks, RF and calibration', xsr='XSR vertical size (10 updates)',
              charge='Charge (LNE, BTE and DR)', cod='H/V COD (10 updates)',
              tunes='H/V tunes', dispersion='H/V dispersion (RF ±2 kHz)', beta='QM trim beta and XSR fit',
              x='Horizontal steerer → X/Y response', y='Vertical steerer → X/Y response')


def tune_snapshot(backend, xsr):
    """Keep independent tune readbacks, even when they predate the XSR window."""
    values={}
    stamps=xsr.get('timestamps',[])
    for pv in ('TBT:TUNE:H','TBT:TUNE:V'):
        try:
            raw=backend.metadata(pv)
            value,stamp=float(raw['value']),float(raw['timestamp'])
            if not np.isfinite([value,stamp]).all():
                raise ValueError('Nonfinite tune or timestamp')
            values[pv]=dict(value=value,ioc_timestamp=stamp,valid=0<value<1,
                            within_xsr_window=bool(stamps[0]<=stamp<=stamps[-1]) if len(stamps) else None)
        except Cancelled:
            raise
        except (RuntimeError,ValueError,TypeError,OSError,KeyError) as exc:
            values[pv]=dict(error=str(exc))
    return dict(read_at=now(),same_shot_verified=False,readbacks=values)


def steerers(backend, fixed):
    return {axis:next((n for n in names if n not in fixed),None)
            for axis,names in [('x',backend.hcorrectors),('y',backend.vcorrectors)]}


def refit_cod(service, excluded):
    opt = Options(bpm_samples=10, excluded_bpms=excluded)
    for attempt in range(2):
        try:
            data = service.observe_current_beam('orbit', opt)
            i = [n.removeprefix('dr:') for n in data['names']].index('MB79R')
            if not data['valid'][i]:
                raise ValueError('MB79R was invalid during COD acquisition.')
            frame = data['frames'][-1]
            values = np.asarray(frame['samples']['y'])[:, i] * 1000.
            if values.shape != (10,) or not np.isfinite(values).all():
                raise ValueError('Expected ten finite MB79R Y samples.')
            data['mb79r'] = dict(values_y_um=values, mean_y_um=float(values.mean()),
                                 sem_y_um=float(values.std(ddof=1)/np.sqrt(len(values))))
            return data
        except Cancelled:
            raise
        except ValueError:
            if attempt:raise
            if service.cancel.wait(3.):service.check_cancel()


def refit_response(service, key, magnet, excluded, progress):
    backend = service.backend
    pv = backend.mapping.get(magnet, {}).get('set')
    def setting():
        value = float(backend.get(pv) if pv else backend.read('correctors',[magnet])[0])
        if not np.isfinite(value):
            raise ValueError(f'Invalid starting setpoint for {magnet}.')
        return value
    start = setting()

    @restoration
    def restore_setting():
        # The response scan restores its readback center. Preserve the original IOC setpoint too.
        if abs(setting()-start) > SETPOINT_TOLERANCE_A:
            if hasattr(backend,'restore_probe'):
                backend.restore_probe('correctors',magnet,start)
            else:
                backend.write('correctors',[magnet],[start])
        actual = setting()
        if abs(actual-start) > SETPOINT_TOLERANCE_A:
            raise RuntimeError(f'{magnet} setpoint restoration unconfirmed.')
        return actual

    try:
        response = diagnostic(service,key,magnet,.05,excluded,progress)
    finally:
        restored = restore_setting()
    response.update(start_set_A=start, restored_set_A=restored, plane_order=['x','y'],
                    cross_plane='y' if key=='x' else 'x')
    return response


def refit_contrasts(stages, cycle):
    a,b,c = [stages[f'{cycle}.{name}']['measurements'] for name in STAGES]
    result = {}
    for key, field in [('xsr', 'mean'), ('cod', 'mean_y_um')]:
        data = [m[key]['data'] for m in (a,b,c)]
        first,half,last = [row[field] if key=='xsr' else row['mb79r'][field] for row in data]
        result['xsr' if key=='xsr' else 'mb79r_y'] = dict(
            half_minus_start_um=half-first, return_minus_start_um=last-first,
            half_minus_bracket_mean_um=half-(first+last)/2)
    for key,axis in [('x',1), ('y',0)]:
        data = [m[key]['data'] for m in (a,b,c)]
        if not all(row['names']==data[0]['names'] and row['actuator']==data[0]['actuator'] for row in data):
            raise ValueError('BPM or steerer mapping changed within a diagnostic cycle.')
        first,half,last = [np.asarray(row['values'][axis], float) for row in data]
        valid = np.logical_and.reduce([row['valid'] for row in data]) & np.isfinite([first,half,last]).all(axis=0)
        result['ZH_to_Y' if key=='x' else 'ZV_to_X'] = dict(
            actuator=data[0]['actuator'], names=data[0]['names'], valid=valid, unit='mm/A',
            half_minus_bracket_mean=np.where(valid,half-(first+last)/2,np.nan))
    return result


def measure_package(backend, path, anchor, cancel, excluded, magnets, destination, update, *, scope='full', plan=None, on_exclude=None,on_warning=None,beta_options=None,on_beta=None,on_trouble=None):
    """Checkpoint completed rows while operate holds the skew lock and restores B to A."""
    steps=diagnostic_steps(scope,beta_options is not None)
    repeat_half = scope == REFIT_SCOPE
    if repeat_half:
        if any(not magnets.get(axis) for axis in ('x','y')):
            raise ValueError('Enable one horizontal and one vertical steerer for the cross-plane responses.')
        if 'MB79R' not in [n.removeprefix('dr:') for n in backend.bpm_names] or 'MB79R' in [n.removeprefix('dr:') for n in excluded]:
            raise ValueError('MB79R must be available and enabled for the two diagnostic cycles.')
    if plan is None:
        kwargs = dict(proposal=DEC11_JOINT_FOUR_PM) if repeat_half else {}
        plan=operate(backend,path,'read_trial',None,cancel.is_set,**kwargs)[4]
    proposal=plan.get('proposal',LEGACY_TRIAL)
    if repeat_half and proposal not in DEC11_HALF_DIAGNOSTICS:
        raise ValueError('Select the Dec 11 4 pm proposal for the two half-amplitude cycles.')
    model=trial_model(proposal)
    service=CorrectionService(backend)
    service.cancel=cancel
    ict=DRICT(backend,cancel) if on_trouble is not None else None
    record=dict(schema='dr-skew-model-diagnostics-1',source_model=model['lattice_sha256'],proposal=proposal,objective=model['objective'],
                machine=backend.identity,started=now(),coils=COILS,anchor_A=anchor,
                scope=scope,planned_measurements=steps,
                calibrated_plan=plan,excluded_bpms=excluded,steerers=magnets,stages={},status='running')
    first_stage = REFIT_STAGES[0] if repeat_half else 'A'
    if repeat_half:
        if 'model_replays' in model:
            curves = saved_curves = model['model_replays']
        else:
            saved_curves = {k:model[k] for k in ('replay','matching_section_replay')}
            curves = {'both-straights': model['replay'], 'matching-section': model['matching_section_replay']}
        if 'priority_models' in model:
            record['priority_models'] = model['priority_models']
        record.update(schema='dr-skew-half-diagnostics-1', fit_sha256=model['fit_sha256'],
                      model_source=model['source'], model_replays=saved_curves,
                      cycle_comparisons={}, restoration_verified=False)
    destination.parent.mkdir(parents=True,exist_ok=True)
    def save():
        save_checkpoint(destination,record)
    save()

    held = set()
    def exclude(event):
        held.update(row['coil'] for row in event['excluded'])
        record['exclusion_event']=event
        save()
        if on_exclude:on_exclude(event)
    def check_measured_state(expected,actual):
        # Compare the IOC skew settings while retaining physical readings in the record.
        check_state(backend,dict(expected,skews=expected['skew_set_A']),
                    dict(actual,skews=actual['skew_set_A']))
    def visit(stage, fraction):
        phase = stage.split('.')[-1]
        part=dict(fraction=fraction,measurements={})
        record['stages'][stage]=part
        for planned_stage,key in steps:
            if planned_stage != stage:continue
            started=now()
            update(stage,key,'Measuring')
            resuming=False
            while True:
                try:
                    if resuming and key!='state':
                        check_measured_state(part['measurements']['state']['data'],capture_state(backend))
                    service.check_cancel()
                    status='Complete'
                    if key=='state':
                        data=capture_state(backend)
                        target = anchor + stage_delta(plan, fraction)
                        values={n.removeprefix('dr:').removesuffix('$SKEW'):v for n,v in data['skew_set_A'].items()}
                        active = np.array([n not in held for n in COILS])
                        if not np.allclose(vector(values)[active],target[active],rtol=0,atol=SETPOINT_TOLERANCE_A):
                            raise ValueError('Skew setpoints differ from the planned diagnostic setting.')
                        if stage!=first_stage:
                            origin=record['stages'][first_stage]['measurements']['state']['data']
                            # B deliberately differs in skew current only.
                            expected=dict(origin,skews=data['skews'],skew_set_A=data['skew_set_A']) if phase=='B' else origin
                            check_measured_state(expected,data)
                    elif key=='beta':
                        beta_path=destination.with_name(destination.stem+'_qmod.json')
                        part['measurements'][key]=dict(started=started,checkpoint=beta_path.name)
                        save()
                        data=run_batch(backend,cancel,beta_path,
                                       lambda percent,msg:update(stage,key,msg),**beta_options)
                        if on_beta:on_beta(data)
                        if data.get('skipped') or not data.get('sr_beta'):status='Partially missing'
                    elif key=='xsr':
                        data=backend.sample_xsr(cancel,count=10,callback=lambda d:update(stage,key,f"{d['count']}/10"))
                        if data['count']!=10 or not data['update_verified'] or not np.isfinite(data['mean']):
                            raise ValueError('10 fresh XSR updates are required.')
                        if repeat_half:
                            effective_fraction = fraction * plan['field_scale']
                            predictions = None if held else {
                                name: replay_value(curve, effective_fraction, 'xsr_um')
                                for name,curve in curves.items()}
                            data = dict(data, tbt_pv_snapshot=tune_snapshot(backend,data),
                                        predicted_xsr_um=predictions, effective_fraction=effective_fraction)
                    elif key=='charge':
                        data={}
                        for section in ('LNE','BTE','DR'):
                            pv=f'BIM:{section}:nparticles'
                            if section=='DR' and ict is not None:
                                sample=ict.good()
                                data[pv]=dict(value=sample['value'],ioc_timestamp=sample['timestamp'])
                                continue
                            try:
                                r=backend.metadata(pv)
                                value,stamp=float(r['value']),float(r['timestamp'])
                                if not np.isfinite([value,stamp]).all():raise ValueError('Nonfinite readback')
                                if section=='DR' and value<=0:raise ValueError('Invalid DR ICT')
                                data[pv]=dict(value=value,ioc_timestamp=stamp)
                            except (ValueError,KeyError,TypeError,RuntimeError,OSError) as exc:
                                data[pv]=dict(error=str(exc))
                                status='Partially missing'
                        data['same_shot_verified']=False
                    elif key=='cod':
                        data = (refit_cod(service, excluded) if repeat_half else
                                service.observe_current_beam('orbit',Options(bpm_samples=10,excluded_bpms=excluded)))
                    elif key=='tunes':
                        readbacks=tune_snapshot(backend,part['measurements']['xsr']['data'])
                        try:
                            data=backend.measure_tunes(cancel=cancel)
                            if np.shape(data['tunes'])!=(2,) or not np.isfinite(data['tunes']).all():
                                raise ValueError('Invalid horizontal or vertical tune.')
                        except (TimeoutError,ValueError,RuntimeError) as exc:
                            service.check_cancel()
                            if on_trouble is not None or backend.profile.get('qmod_tunes',{}).get('mode')!='pvs':raise
                            data=dict(error=str(exc))
                            status='Missing'
                        data=dict(data,tbt_pv_snapshot=readbacks)
                    elif repeat_half and key in ('x','y'):
                        data = refit_response(service,key,magnets[key],excluded,lambda p,msg:update(stage,key,f'{p}%'))
                    elif key in ('x','y') and magnets[key] is None:
                        data=dict(error='No enabled steerer.')
                        status='Missing'
                    else:
                        data=diagnostic(service,key,magnets.get(key),4. if key=='dispersion' else .05,
                                        excluded,lambda p,msg:update(stage,key,f'{p}%'))
                    part['measurements'][key]=dict(status=status,started=started,time=now(),data=data)
                    save()
                    service.check_cancel()
                    break
                except Cancelled as exc:
                    part['measurements'].setdefault(key,{})['error']=str(exc)
                    update(stage,key,'Saved and ended' if isinstance(exc,SaveAndEnd) else 'Interrupted')
                    raise
                except (ValueError,RuntimeError,OSError) as exc:
                    part['measurements'].setdefault(key,{})['error']=str(exc)
                    update(stage,key,'Interrupted' if on_trouble is None else 'Paused')
                    if on_trouble is None:raise
                    save()
                    message=f'{stage} {LABELS[key]}: {exc}  |  Saved: {destination}'
                    if isinstance(exc,DRICTTrip):on_trouble(message,recovery_check=ict.recovery_check(exc.minimum))
                    else:on_trouble(message)
                    resuming=True
            if repeat_half and key == 'xsr':
                predictions = data['predicted_xsr_um']
                expected = (f"{min(predictions.values()):.2f}–{max(predictions.values()):.2f} µm"
                            if predictions else 'unavailable (excluded coils)')
                status = f"Complete · Measured {data['mean']:.2f} µm\nModel {expected}"
            if repeat_half and key == 'cod':
                before = record['stages'][stage.split('.')[0]+'.A']['measurements']['cod']['data']['mb79r']['mean_y_um']
                dy = data['mb79r']['mean_y_um'] - before
                status = f"Complete · ΔY {dy:+.1f} µm"
            update(stage,key,status)
        check_measured_state(part['measurements']['state']['data'],capture_state(backend))

        if repeat_half and phase == 'A2':
            cycle = stage.split('.')[0]
            record['cycle_comparisons'][cycle] = refit_contrasts(record['stages'], cycle)
            save()

    try:
        values=operate(backend,path,'diagnose',None,cancel.is_set,proposal=proposal,preview_anchor=anchor,visit=visit,preview_plan=plan,on_exclude=exclude,on_warning=on_warning,repeat_half=repeat_half)
        if not repeat_half:
            a,b,end=(record['stages'][k] for k in STAGES)
            means=[s['measurements']['xsr']['data']['mean'] for s in (a,b,end)]
            scale=plan['field_scale']
            record['xsr_comparison']=dict(measured_B_minus_A_um=means[1]-(means[0]+means[2])/2,
                                          predicted_B_minus_A_um=None if held else predicted_xsr(model,b['fraction']*scale)-predicted_xsr(model,a['fraction']*scale),
                                          A_drift_um=means[2]-means[0])
            record['response_changes']={}
            for key in ('x','y','dispersion'):
                if key not in DIAGNOSTIC_SCOPES[scope]:continue
                left,right=(part['measurements'][key] for part in (a,b))
                if left['status']==right['status']=='Complete' and left['data']['names']==right['data']['names']:
                    record['response_changes'][key]=diagnostic_change(right['data'],left['data'])
        record['restoration_verified']=True
        missing=any(v['status']!='Complete' for stage in record['stages'].values() for v in stage['measurements'].values())
        record.update(status='complete_with_missing' if missing else 'complete',final_set_A=values[0],final_read_A=values[1])
    except Exception as exc:
        record.update(status='saved_and_ended' if isinstance(exc,SaveAndEnd) else 'interrupted',error=str(exc))
        baseline=record['stages'].get(first_stage,{}).get('measurements',{}).get('state',{}).get('data')
        if baseline is not None:
            try:
                check_measured_state(baseline,capture_state(backend))
                record['restoration_verified']=True
            except Exception as check_error:
                record.update(restoration_verified=False,restoration_error=str(check_error))
                if isinstance(exc,SaveAndEnd):
                    record['status']='interrupted'
                    raise RuntimeError(f'{exc} · Restoration unconfirmed: {check_error}') from check_error
        raise
    finally:
        record['finished']=now()
        save()
    return values,record['status']


class TrialOrbitMonitor:
    """Sample MB79R alongside XSR updates, using the BPM IOC clock for freshness."""
    def __init__(self, backend):
        self.backend = backend
        self.samples = {}
        self.last_timestamp = None
        self.reason = 'No fresh BPM update'
        self.read(None)  # Discard the frame already present at the start of this stage.

    def read(self, xsr_timestamp):
        try:
            pv = self.backend.profile['orbit']['packed_pv']
            record = self.backend.metadata(pv)
            timestamp = float(record['timestamp'])
            if not np.isfinite(timestamp) or record.get('severity', 0) >= 2:
                raise ValueError('Invalid BPM timestamp or alarm')
            previous = self.last_timestamp
            if previous is not None and timestamp <= previous:
                self.reason = 'No fresh BPM update'
                return
            self.last_timestamp = timestamp
            if previous is None or xsr_timestamp is None:
                return
            frame = self.backend.orbit({pv: record['value']})
            i = list(frame['names']).index('MB79R')
            if frame['position_unit'] != 'mm' or not frame['valid'][i] or not np.isfinite(frame['y'][i]):
                raise ValueError('Invalid MB79R Y')
            self.samples[xsr_timestamp] = dict(bpm_timestamp=timestamp, y_um=float(frame['y'][i])*1000)
        except Cancelled:
            raise
        except (KeyError, IndexError, ValueError, TypeError, RuntimeError, OSError) as exc:
            self.reason = str(exc)

    def result(self, xsr, baseline_um):
        # XSR can replace outliers or repeat the acquisition after an RF pause.
        rows = [dict(xsr_timestamp=t, **self.samples[t]) for t in xsr['timestamps'] if t in self.samples]
        mean = float(np.mean([r['y_um'] for r in rows])) if rows else None
        delta = mean-baseline_um if mean is not None and baseline_um is not None else None
        return dict(bpm='MB79R', mean_y_um=mean, delta_y_um=delta, count=len(rows),
                    samples=rows, same_shot_verified=False, missing_reason=None if rows else self.reason)
