"""Paired measurements for the December skew model at reproducible current settings."""
import numpy as np

from Knobs.DRCorrection.core import Cancelled, CorrectionService, Options
from .qm_checkpoint import save_checkpoint
from .shift_package import capture_state, check_state, diagnostic, diagnostic_change, now
from .skew_targets import COILS, SETPOINT_TOLERANCE_A, operate, predicted_xsr, trial_model, vector

STAGES = ('A', 'B', 'A2')
ITEMS = ('state', 'xsr', 'charge', 'cod', 'tunes', 'dispersion', 'x', 'y')
RETURN_ITEMS = ITEMS[:5]
LABELS = dict(state='磁石設定・実電流・RF・校正', xsr='XSR 縦サイズ（10更新）',
              charge='電荷（LNE・BTE・DR）', cod='水平・垂直COD（10更新）',
              tunes='水平・垂直チューン', dispersion='水平・垂直分散（RF ±2 kHz）',
              x='水平ステア → X/Y 応答', y='垂直ステア → X/Y 応答')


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


def measure_package(backend, path, anchor, cancel, excluded, magnets, destination, update, *, plan=None, on_exclude=None,on_warning=None):
    """Checkpoint completed rows while operate holds the skew lock and restores B to A."""
    model=trial_model()
    if plan is None:
        plan=operate(backend,path,'read_trial',None,cancel.is_set)[4]
    service=CorrectionService(backend)
    service.cancel=cancel
    record=dict(schema='dr-skew-model-diagnostics-1',source_model=model['lattice_sha256'],
                machine=backend.identity,started=now(),coils=COILS,anchor_A=anchor,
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
        for key in (RETURN_ITEMS if stage=='A2' else ITEMS):
            update(stage,key,'測定中')
            try:
                service.check_cancel()
                status='完了'
                if key=='state':
                    data=capture_state(backend)
                    target = anchor + fraction * vector(plan['delta_A'])
                    values={n.removeprefix('dr:').removesuffix('$SKEW'):v for n,v in data['skew_set_A'].items()}
                    active = np.array([n not in held for n in COILS])
                    if not np.allclose(vector(values)[active],target[active],rtol=0,atol=SETPOINT_TOLERANCE_A):
                        raise ValueError('診断点のスキュー設定電流が予定条件と一致しません。')
                    if stage!='A':
                        origin=record['stages']['A']['measurements']['state']['data']
                        # B deliberately differs in skew current only.
                        expected=dict(origin,skews=data['skews'],skew_set_A=data['skew_set_A']) if stage=='B' else origin
                        check_measured_state(expected,data)
                elif key=='xsr':
                    data=backend.sample_xsr(cancel,count=10,callback=lambda d:update(stage,key,f"{d['count']}/10"))
                    if data['count']!=10 or not data['update_verified'] or not np.isfinite(data['mean']):
                        raise ValueError('XSRの新規10更新が必要です。')
                elif key=='charge':
                    data={}
                    for section in ('LNE','BTE','DR'):
                        pv=f'BIM:{section}:nparticles'
                        try:
                            r=backend.metadata(pv)
                            value,stamp=float(r['value']),float(r['timestamp'])
                            if not np.isfinite([value,stamp]).all():raise ValueError('非有限の読値')
                            data[pv]=dict(value=value,ioc_timestamp=stamp)
                        except (ValueError,KeyError,TypeError,RuntimeError,OSError) as exc:
                            data[pv]=dict(error=str(exc))
                            status='一部欠測'
                    data['same_shot_verified']=False
                elif key=='cod':
                    data=service.observe_current_beam('orbit',Options(bpm_samples=10,excluded_bpms=excluded))
                elif key=='tunes':
                    readbacks=tune_snapshot(backend,part['measurements']['xsr']['data'])
                    try:
                        data=backend.measure_tunes(cancel=cancel)
                        if np.shape(data['tunes'])!=(2,) or not np.isfinite(data['tunes']).all():
                            raise ValueError('水平・垂直チューンが無効です。')
                    except (TimeoutError,ValueError,RuntimeError) as exc:
                        service.check_cancel()
                        if backend.profile.get('qmod_tunes',{}).get('mode')!='pvs':raise
                        data=dict(error=str(exc))
                        status='欠測'
                    data=dict(data,tbt_pv_snapshot=readbacks)
                elif key in ('x','y') and magnets[key] is None:
                    data=dict(error='使用可能なステアがありません。')
                    status='欠測'
                else:
                    data=diagnostic(service,key,magnets.get(key),4. if key=='dispersion' else .05,
                                    excluded,lambda p,msg:update(stage,key,f'{p}%'))
                part['measurements'][key]=dict(status=status,time=now(),data=data)
                service.check_cancel()
                save()
            except Exception as exc:
                part['measurements'].setdefault(key,{})['error']=str(exc)
                update(stage,key,'中断')
                raise
            update(stage,key,status)
        check_measured_state(part['measurements']['state']['data'],capture_state(backend))

    try:
        values=operate(backend,path,'diagnose',None,cancel.is_set,preview_anchor=anchor,visit=visit,preview_plan=plan,on_exclude=exclude,on_warning=on_warning)
        a,b,end=(record['stages'][k] for k in STAGES)
        means=[s['measurements']['xsr']['data']['mean'] for s in (a,b,end)]
        scale=plan['field_scale']
        record['xsr_comparison']=dict(measured_B_minus_A_um=means[1]-(means[0]+means[2])/2,
                                      predicted_B_minus_A_um=None if held else predicted_xsr(model,b['fraction']*scale)-predicted_xsr(model,a['fraction']*scale),
                                      A_drift_um=means[2]-means[0])
        record['response_changes']={}
        for key in ('dispersion','x','y'):
            left,right=(part['measurements'][key] for part in (a,b))
            if left['status']==right['status']=='完了' and left['data']['names']==right['data']['names']:
                record['response_changes'][key]=diagnostic_change(right['data'],left['data'])
        record['restoration_verified']=True
        missing=any(v['status']!='完了' for stage in record['stages'].values() for v in stage['measurements'].values())
        record.update(status='complete_with_missing' if missing else 'complete',final_set_A=values[0],final_read_A=values[1])
    except Exception as exc:
        record.update(status='interrupted',error=str(exc))
        baseline=record['stages'].get('A',{}).get('measurements',{}).get('state',{}).get('data')
        if baseline is not None:
            try:
                check_measured_state(baseline,capture_state(backend))
                record['restoration_verified']=True
            except Exception as check_error:
                record.update(restoration_verified=False,restoration_error=str(check_error))
        raise
    finally:
        record['finished']=now()
        save()
    return values,record['status']
