"""Paired measurements for the December skew model at reproducible current settings."""
import numpy as np

from Knobs.DRCorrection.core import Cancelled, CorrectionService, Options
from .qm_checkpoint import SaveAndEnd,save_checkpoint
from .qmod_xsr import run_batch
from .dr_ict import DRICT, DRICTTrip
from .shift_package import capture_state, check_state, diagnostic, diagnostic_change, now
from .skew_targets import COILS, LEGACY_TRIAL, SETPOINT_TOLERANCE_A, operate, predicted_xsr, trial_model, vector

STAGES = ('A', 'B', 'A2')
RETURN_ITEMS = ('state', 'xsr', 'charge', 'cod', 'tunes')
DIAGNOSTIC_SCOPES = {
    'core': RETURN_ITEMS,
    'coupling': RETURN_ITEMS + ('x', 'y'),
    'full': RETURN_ITEMS + ('x','y','dispersion'),
}
ITEMS = (*DIAGNOSTIC_SCOPES['full'], 'beta')


def diagnostic_steps(scope, include_beta=False):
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


def measure_package(backend, path, anchor, cancel, excluded, magnets, destination, update, *, scope='full', plan=None, on_exclude=None,on_warning=None,beta_options=None,on_beta=None,on_trouble=None):
    """Checkpoint completed rows while operate holds the skew lock and restores B to A."""
    steps=diagnostic_steps(scope,beta_options is not None)
    if plan is None:
        plan=operate(backend,path,'read_trial',None,cancel.is_set)[4]
    proposal=plan.get('proposal',LEGACY_TRIAL)
    model=trial_model(proposal)
    service=CorrectionService(backend)
    service.cancel=cancel
    ict=DRICT(backend,cancel) if on_trouble is not None else None
    record=dict(schema='dr-skew-model-diagnostics-1',source_model=model['lattice_sha256'],proposal=proposal,objective=model['objective'],
                machine=backend.identity,started=now(),coils=COILS,anchor_A=anchor,
                scope=scope,planned_measurements=steps,
                calibrated_plan=plan,excluded_bpms=excluded,steerers=magnets,stages={},status='running')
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
                        target = anchor + fraction * vector(plan['delta_A'])
                        values={n.removeprefix('dr:').removesuffix('$SKEW'):v for n,v in data['skew_set_A'].items()}
                        active = np.array([n not in held for n in COILS])
                        if not np.allclose(vector(values)[active],target[active],rtol=0,atol=SETPOINT_TOLERANCE_A):
                            raise ValueError('Skew setpoints differ from the planned diagnostic setting.')
                        if stage!='A':
                            origin=record['stages']['A']['measurements']['state']['data']
                            # B deliberately differs in skew current only.
                            expected=dict(origin,skews=data['skews'],skew_set_A=data['skew_set_A']) if stage=='B' else origin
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
                        data=service.observe_current_beam('orbit',Options(bpm_samples=10,excluded_bpms=excluded))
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
                    elif key in ('x','y') and magnets[key] is None:
                        data=dict(error='No enabled steerer.')
                        status='Missing'
                    else:
                        data=diagnostic(service,key,magnets.get(key),4. if key=='dispersion' else .05,
                                        excluded,lambda p,msg:update(stage,key,f'{p}%'))
                    part['measurements'][key]=dict(status=status,started=started,time=now(),data=data)
                    service.check_cancel()
                    save()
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
            update(stage,key,status)
        check_measured_state(part['measurements']['state']['data'],capture_state(backend))

    try:
        values=operate(backend,path,'diagnose',None,cancel.is_set,proposal=proposal,preview_anchor=anchor,visit=visit,preview_plan=plan,on_exclude=exclude,on_warning=on_warning)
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
        baseline=record['stages'].get('A',{}).get('measurements',{}).get('state',{}).get('data')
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
