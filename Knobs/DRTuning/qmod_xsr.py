"""Sequential Q modulation with current, ICT and resonance limits."""
from pathlib import Path
import json
from time import time
import numpy as np
from Knobs.DRCorrection.core import Cancelled
from .dispersion import quad_limits
from .dr_ict import DRICT, DRICTTrip, ICT
from .hardware import quadrupole_supply
from .power_pause import restoration
from .optics import fit_qmod
from .qm_checkpoint import SaveAndEnd, prepare_destination, save_checkpoint, save_recovery
from .qmod_reference import BATCH_TARGETS, PRESETS, REFERENCE
from .sr_beta import fit_sr_beta
from .tune_resonance import DEFAULT_RESONANCE_ORDER, DEFAULT_TUNE_CLEARANCE, fractional_pair, predict_tunes, resonance_label, resonance_on_path

MIN_ICT_FRACTION = .80
DEFAULT_BETA_RELATIVE_ERROR = .20
MIN_K1L_SPAN = 1.e-12


def wider_window(low, high, allowed):
    """Double the measured span, using the free side when the other is limited."""
    lower, upper = allowed
    if 2*(high-low) >= upper-lower:
        return lower,upper
    width = 2*(high-low)
    left = max(lower, min((low+high-width)/2, upper-width))
    return min(low,left), max(high,min(upper,left+width))


class UnusableBetaGrid(ValueError):
    """The magnet cannot supply a usable five-point beta measurement."""


class OperatorPause(Exception):
    """Leave the probe transaction and restore its current before waiting."""


def qm7_low_window(backend, origin, low, high, lower, check):
    """Locate the responsive side of QM7R.2's upper calibration plateau."""
    name='QM7R.2'
    width=high-low
    top=min(origin,high)
    if top<=lower:
        raise UnusableBetaGrid(f'{name}: no lower-current window available.')
    def strength(current):
        check()
        k=backend.quadrupole_k1l(name,current)
        if not np.isfinite(k):raise ValueError(f'{name}: invalid K1L calibration.')
        return k
    k_top=strength(top)
    probe=min(width/8,backend.quadrupole_tolerance(name,origin),top-lower)
    if abs(k_top-strength(top-probe))<MIN_K1L_SPAN:
        # The op-base QM7R calibration is monotone across the upper edge.
        active,flat=lower,top
        if abs(k_top-strength(active))<MIN_K1L_SPAN:
            raise UnusableBetaGrid(f'{name}: no calibrated K1L span on the low-current side [{lower:g}, {top:g}] A.')
        for _ in range(32):
            middle=(active+flat)/2
            if abs(k_top-strength(middle))<MIN_K1L_SPAN:
                flat=middle
            else:
                active=middle
            if flat-active<=max(probe/8,1.e-7):break
        top=active-min(probe,(active-lower)/8)
    bottom=low if low<top else top-width
    return max(lower,bottom),top


def fit_completed_sessions(sessions,transport):
    names=[s['name'] for s in sessions]
    return {axis:fit_sr_beta(names,[s['fit']['beta_m'][i] for s in sessions],transport['planes'][axis])
            for i,axis in enumerate(('x','y'))}


def read_qmod_results(path):
    data=json.loads(path.read_text())
    schema=data.get('schema') if isinstance(data,dict) else None
    if schema=='dr-skew-model-diagnostics-1':
        beta=data.get('stages',{}).get('A',{}).get('measurements',{}).get('beta',{})
        if 'data' in beta:data=beta['data']
        elif beta.get('checkpoint'):
            data=json.loads(path.with_name(beta['checkpoint']).read_text())
        else:raise ValueError('This diagnostic file has no beta measurement.')
        schema=data.get('schema')
    if schema=='dr-qmod-xsr-1':
        batch=data
    elif schema=='dr-qmod-partial-1':
        batch=dict(status=data['status'],targets=[data['name']],sessions=[],
                   attempts=[dict(name=data['name'],rows=data['rows'])],pause_reason=data.get('error',''))
    elif isinstance(data,dict) and data and set(data)<= {'x','y'} and all(isinstance(plane,dict) and 'monitors' in plane for plane in data.values()):
        batch=dict(status='complete',sessions=[],targets=[],sr_beta=data)
    else:
        records=data if isinstance(data,list) else [data]
        if not records or not all(isinstance(r,dict) and r.get('schema')=='dr-qmod-1' for r in records):
            raise ValueError('Select a Q modulation measurement, XSR beta fit or skew diagnostics file.')
        batch=dict(status='complete',sessions=records,targets=[r['name'] for r in records],transport=json.loads(REFERENCE.read_text()))
    return batch


def batch_sr_beta(batch):
    if batch.get('sr_beta'):
        return batch['sr_beta']
    if batch.get('sr_beta_note'):
        raise ValueError(batch['sr_beta_note'])
    sessions=batch['sessions']
    if len(sessions)<3:
        raise ValueError('XSR fit needs at least three measured trims.')
    if not batch.get('transport'):
        raise ValueError('QM result has no SR transport calibration.')
    return fit_completed_sessions(sessions,batch['transport'])


def assess_beta_fit(rows, limit):
    strengths = [r['k1l'] for r in rows]
    if np.ptp(strengths) < MIN_K1L_SPAN:
        return None, 'No measured K1L span'
    tunes = np.array([r['tunes'] for r in rows])
    fit = fit_qmod(strengths,tunes)
    beta, error = fit['beta_m'], fit['beta_error_m']
    resolved = (beta > 0) & (np.ptp(tunes,axis=0) > 0)
    relative = np.divide(error,beta,out=np.full(2,np.inf),where=resolved)
    fit['relative_standard_error'] = relative
    reasons = []
    for axis, ratio in zip(('X','Y'),relative):
        if not np.isfinite(ratio):
            reasons.append(f'{axis} tune slope unresolved')
        elif ratio > limit:
            reasons.append(f'{axis} beta relative error {ratio:.1%} exceeds {limit:.1%}')
    return fit, ', '.join(reasons)


def run_batch(backend,cancel,path,progress=lambda *_:None,*,on_tune=None,on_magnet=None,on_points=None,on_trouble=None,pause_requested=None,tune_clearance=DEFAULT_TUNE_CLEARANCE,targets=None,full_span_A=None,use_presets=True,fit_xsr=True,previous_ranges=None,max_relative_error=DEFAULT_BETA_RELATIVE_ERROR,max_order=DEFAULT_RESONANCE_ORDER):
    if max_order not in (3,4) or not isinstance(max_order,int):
        raise ValueError('QM scans must guard resonance orders 1–3 or 1–4')
    if not np.isfinite(max_relative_error) or max_relative_error<=0:
        raise ValueError('Beta relative error limit must be finite and positive')
    if not np.isfinite(tune_clearance) or tune_clearance<=0:
        raise ValueError('Tune clearance must be finite and positive')
    names=list(PRESETS if targets is None else targets)
    if not names or len(set(names))!=len(names) or set(names)-set(BATCH_TARGETS):
        raise ValueError('Select supported, distinct beta scan targets')
    if (not use_presets or any(n not in PRESETS for n in names)) and (full_span_A is None or not np.isfinite(full_span_A) or full_span_A<=0):
        raise ValueError('Enter a positive full current span')
    path=Path(path)
    transport=json.loads(REFERENCE.read_text())
    for plane in transport['planes'].values():
        plane['bpms']=[r for r in plane['bpms'] if r['name'] in names]
    data=dict(schema='dr-qmod-xsr-1',status='preflight',source=backend.label,
              ict_pv=ICT,charge_fraction=MIN_ICT_FRACTION,ict_by_magnet={},presets_A={},previous_ranges={},targets=names,full_span_A=full_span_A,fit_xsr=fit_xsr,transport=transport,
              max_beta_relative_error=max_relative_error,tune_clearance=tune_clearance,resonance_orders=list(range(1,max_order+1)),sessions=[],skipped=[],attempts=[],restorations=[])
    def save():
        nonlocal path
        try:
            save_checkpoint(path,data)
        except OSError:
            if on_trouble is None:raise
            original=path
            path=save_recovery(path,data)
            if original!=path:
                data['recovery_file']=str(path)
                progress(0,f'QM checkpoint moved to {path}')
                save_checkpoint(path,data)
    try:
        prepare_destination(path)
    except OSError:
        if on_trouble is None:raise
        save()
    def check():
        if cancel.is_set():raise Cancelled('QM beta measurement cancelled.')
    ict=DRICT(backend,cancel)
    def guarded(name):
        p=quadrupole_supply(backend,name)
        setting=float(backend.get(p['set']))
        actual=float(backend.quadrupole_current(name))
        if not np.isfinite([setting,actual]).all() or abs(actual-setting)>backend.quadrupole_tolerance(name,setting):
            raise ValueError(f'{name} starting setpoint {setting:g} A differs from readback {actual:g} A.')
        return setting

    @restoration
    def restore_baseline(name,origin):
        backend.restore_quadrupole_current(name,origin)
        if abs(guarded(name)-origin)>1.e-6:
            raise RuntimeError('Could not verify restoration to the starting current: '+name)

    def pause(message,*,manual=False,ict_trip=None):
        check()
        data.update(status='paused',pause_reason=message)
        save()
        notice=f'{message}  |  Saved: {path}'
        if manual:
            on_trouble(notice,manual=True)
            pause_requested.clear()
        elif ict_trip is not None:on_trouble(notice,recovery_check=ict.recovery_check(ict_trip.minimum))
        else:on_trouble(notice)
        check()
        data.pop('pause_reason',None)

    def verify_origins():
        for magnet,initial in origins.items():
            if abs(guarded(magnet)-initial)>1.e-6:
                raise RuntimeError('Setting differs from the starting value: '+magnet)

    try:
        backend.validate_tune_measurement()
        origins={};ranges={};supply_limits={}
        for name in names:
            check();origin=guarded(name);lo,hi=quad_limits(backend,name)
            if not np.isfinite([lo,hi]).all() or lo>=hi:raise ValueError('Invalid limits: '+name)
            seed=(previous_ranges or {}).get(name)
            if seed:
                prior_low,prior_high=seed['targets_A']
                low=origin+(prior_low-seed['origin_A'])
                high=origin+(prior_high-seed['origin_A'])
                data['previous_ranges'][name]=seed
            elif use_presets and name in PRESETS:low,high=PRESETS[name]
            else:low,high=origin-full_span_A/2,origin+full_span_A/2
            data['presets_A'][name]=[low,high]
            supply_limits[name]=[lo,hi]
            if high<=lo or low>=hi:
                width=min(high-low,hi-lo)
                low=max(lo,min(origin-width/2,hi-width))
                high=min(hi,low+width)
            else:
                low,high=max(low,lo),min(high,hi)
            backend.validate_quadrupole_targets(name,[origin,low,high])
            origins[name]=origin;ranges[name]=[low,high]
        data.update(origin_A=origins,limited_ranges_A=ranges,supply_limits_A=supply_limits,range_adjustments=[])
        def measure_magnet(index,name,resume):
            check();origin=origins[name];low,high=resume.get('range',ranges[name])
            if guarded(name)!=origin:raise RuntimeError('Setpoint changed after start: '+name)
            reference=data['ict_by_magnet'].get(name)
            if reference is None:
                progress(100*index//len(names),f'{name}: measuring starting ICT (3 updates)')
                baseline=[ict.good(fresh=i==0) for i in range(3)]
                start=float(np.median([r['value'] for r in baseline]))
                threshold=MIN_ICT_FRACTION*start
                reference=dict(baseline_ict=baseline,reference_ict=start,minimum_ict=threshold)
                data['ict_by_magnet'][name]=reference
                if index==0:
                    # Preserve the initial reference for readers of earlier batch files.
                    data.update(**reference,initial_ict_magnet=name)
            threshold=reference['minimum_ict']
            data['status']='measuring'
            save()
            permitted_low,permitted_high=resume.get('permitted',supply_limits[name])
            reference_beta=np.array([next(row['reference_beta_m'] for row in transport['planes'][axis]['bpms']
                                          if row['name']==name) for axis in ('x','y')])
            if not np.isfinite(reference_beta).all() or min(reference_beta)<=0:
                raise ValueError(f'{name}: invalid reference beta for tune prediction')
            def read_pair(current):
                reading=backend.measure_tunes(cancel=cancel)
                pair=fractional_pair(reading['tunes'])
                if on_tune:on_tune(name,float(current),pair.tolist())
                return reading,pair
            dirty=False
            skip_reason=None
            try:
                if name=='QM7R.2' and 'range' not in resume:
                    previous=[low,high]
                    low,high=qm7_low_window(backend,origin,low,high,permitted_low,check)
                    permitted_high=high
                    if [low,high]!=previous:
                        data['range_adjustments'].append(dict(name=name,requested_A=previous,range_A=[low,high],
                            reason='Selected low-current side with calibrated K1L response'))
                for attempt in range(1,10):
                    check()
                    live_low,live_high=quad_limits(backend,name)
                    if not np.isfinite([live_low,live_high]).all() or live_low>=live_high:
                        raise ValueError(f'{name}: invalid supply limits')
                    allowed=(max(permitted_low,live_low),min(permitted_high,live_high))
                    low, high = max(low,allowed[0]), min(high,allowed[1])
                    if low >= high:
                        raise UnusableBetaGrid(f'{name}: no current span within the supply and beam limits {allowed} A')
                    grid=np.linspace(low,high,5)
                    backend.validate_quadrupole_targets(name,[origin,*grid])
                    retained=resume.get('rows',[]) if resume.get('range')==[low,high] else []
                    rows=list(retained);failed=None;charge_trip=None
                    resume.update(range=[low,high],permitted=[permitted_low,permitted_high],rows=rows)
                    if on_points:on_points(name,list(rows))
                    planned_k=[backend.quadrupole_k1l(name,float(v)) for v in grid]
                    entry=dict(name=name,range_A=[low,high],planned_current_A=grid,planned_k1l=planned_k,points=[],rows=rows)
                    data['attempts'].append(entry)
                    if not np.isfinite(planned_k).all():
                        raise ValueError(f'{name}: nonfinite calibrated K1L for the requested grid.')
                    if name=='QM7R.2' and np.any(abs(np.diff(planned_k))<MIN_K1L_SPAN):
                        raise UnusableBetaGrid(f'{name}: low-current grid lacks five distinct calibrated K1L values.')
                    if np.ptp(planned_k)<MIN_K1L_SPAN:
                        reason=f'No calibrated K1L span across [{low:g}, {high:g}] A (K1L {planned_k[0]:.8g} 1/m)'
                        entry['reason']=reason
                        new_low,new_high=wider_window(low,high,allowed)
                        if (new_low>=low and new_high<=high) or attempt==9:
                            raise UnusableBetaGrid(f'{name}: {reason}. No usable grid found within limits or retries.')
                        data['range_adjustments'].append(dict(name=name,requested_A=[low,high],
                            allowed_A=allowed,range_A=[new_low,new_high],reason=reason))
                        progress(100*index//len(names),f'{name}: {reason}. Checking a wider range in calibration only.')
                        low,high=new_low,new_high
                        continue
                    progress(100*index//len(names),f'{name}: checking starting tunes at {origin:g} A')
                    baseline_ict=ict.good(threshold)
                    baseline_reading,start_pair=read_pair(origin)
                    entry['starting_tune']=baseline_reading
                    hit=resonance_on_path(start_pair,start_pair,tune_clearance,max_order)
                    if hit:
                        entry['resonance_at_start']=hit
                        line=resonance_label(hit['m'],hit['n'],hit['p'])
                        raise ValueError(f"{name}: starting tune is within {tune_clearance:g} of {line}. Scan stopped at baseline.")
                    history=[(backend.quadrupole_k1l(name,origin),start_pair)]
                    previous_current=origin
                    ordered=sorted(grid,key=lambda v:abs(v-origin))
                    # Resolve the local tune slope with a short first excursion.
                    # When the origin is outside the preset, check the approach using the reference optics.
                    outside_center=[v for v in ordered if abs(v-origin)>1.e-9]
                    steps=[(value,False) for value in ordered]
                    if low<=origin<=high and outside_center and abs(outside_center[0]-origin)>.05:
                        pilot=origin+np.copysign(.05,outside_center[0]-origin)
                        steps.insert(ordered.index(outside_center[0]),(pilot,True))
                    reason=f'ICT below {MIN_ICT_FRACTION:.0%}'
                    for value,is_pilot in steps:
                        check()
                        if pause_requested is not None and pause_requested.is_set():raise OperatorPause()
                        if not is_pilot and any(r['target_A']==value for r in retained):
                            continue
                        label='tune probe' if is_pilot else f'point {len(rows)+1}/5'
                        progress((100*index+len(rows)*20)//len(names),f'{name} ({index+1}/{len(names)}) {label}, {value:+.3f} A, range {low:.3f} – {high:.3f} A')
                        point=dict(target_A=float(value),tune_probe=is_pilot)
                        entry['points'].append(point)
                        target_k=backend.quadrupole_k1l(name,float(value))
                        last_pair=history[-1][1]
                        for estimate in predict_tunes(history,target_k,reference_beta):
                            hit=resonance_on_path(last_pair,estimate,tune_clearance,max_order)
                            if hit:
                                point.update(predicted_tunes=estimate.tolist(),resonance=hit,command_sent=False)
                                reason='predicted resonance approach'
                                break
                        if hit:
                            failed=value
                            break
                        at_start=not dirty and abs(value-origin)<1.e-10
                        if not at_start:
                            dirty=True
                            backend.set_quadrupole_current(name,float(value))
                        point['command_sent']=not at_start
                        try:
                            point['before_ict']=baseline_ict if at_start else ict.good(threshold)
                            use_baseline_reading=at_start
                            while True:
                                try:
                                    reading,pair=(baseline_reading,start_pair) if use_baseline_reading else read_pair(value)
                                except TimeoutError as exc:
                                    check()
                                    if on_trouble is not None or name!='QM7R.2':raise
                                    raise UnusableBetaGrid(f'{name}: tune acquisition timed out at {value:g} A: {exc}') from exc
                                point['tunes']=pair.tolist()
                                hit=resonance_on_path(last_pair,pair,tune_clearance,max_order)
                                if hit:
                                    point['resonance']=hit
                                    reason='measured resonance approach'
                                    failed=value
                                    break
                                point['after_ict']=ict.good(threshold)
                                if not point['after_ict'].get('preceding_bad_updates'):break
                                check()
                                if pause_requested is not None and pause_requested.is_set():raise OperatorPause()
                                point['before_ict']=point['after_ict']
                                use_baseline_reading=False
                        except DRICTTrip as exc:
                            if exc.low_sample is None:raise
                            point['rejected_ict']=exc.low_sample
                            charge_trip=exc
                            failed=value
                        if failed is not None:
                            break
                        actual=backend.quadrupole_current(name)
                        if not np.isfinite(actual) or abs(actual-value)>backend.quadrupole_tolerance(name,value):
                            raise ValueError(name+' current changed during tune acquisition.')
                        field=backend.quadrupole_field_check(name,actual)
                        if field is not None and not field['within_tolerance']:raise ValueError(name+' field calibration differs.')
                        sample=(backend.quadrupole_k1l(name,actual),pair)
                        if abs(actual-previous_current)<=2*backend.quadrupole_tolerance(name,value):
                            history[-1]=sample
                        else:
                            history.append(sample)
                        previous_current=actual
                        if not is_pilot:
                            rows.append(dict(used=True,current_A=actual,k1l=sample[0],
                                             measurement=reading,field_check=field,**point))
                            save()
                            if on_points:on_points(name,list(rows))
                    if failed is None:
                        rows.sort(key=lambda r:r['current_A'])
                        fit, reason = assess_beta_fit(rows,max_relative_error)
                        entry.update(rows=rows,fit=fit)
                        if name=='QM7R.2' and np.any(np.diff(np.sort([r['k1l'] for r in rows]))<MIN_K1L_SPAN):
                            reason='Low-current scan did not produce five distinct measured K1L values'
                            entry['reason']=reason
                            raise UnusableBetaGrid(f'{name}: {reason}.')
                        if not reason:
                            break
                        entry['reason']=reason
                        if fit is None:
                            currents=[r['current_A'] for r in rows]
                            raise UnusableBetaGrid(f"{name}: {reason} despite a predicted span of {np.ptp(planned_k):.6g} 1/m. "
                                             f"Readbacks [{min(currents):.6g}, {max(currents):.6g}] A, "
                                             f"K1L {rows[0]['k1l']:.8g} 1/m. Check readback and main/trim calibration.")
                        new_low,new_high=wider_window(low,high,allowed)
                        if (new_low>=low and new_high<=high) or attempt==9:
                            raise UnusableBetaGrid(f'{name}: {reason} in [{low:g}, {high:g}] A; no further widening within limits or retries.')
                        data['range_adjustments'].append(dict(name=name,requested_A=[low,high],
                            allowed_A=allowed,range_A=[new_low,new_high],reason=reason))
                        progress(100*index//len(names),f'{name}: {reason}. Retrying [{new_low:g}, {new_high:g}] A.')
                        resume.pop('rows',None)
                        if dirty:
                            restore_baseline(name,origin);dirty=False
                        save()
                        low,high=new_low,new_high
                        continue
                    resume.pop('rows',None)
                    entry.update(rejected_A=float(failed),reason=reason)
                    detail=reason
                    if 'resonance' in point:
                        line=resonance_label(hit['m'],hit['n'],hit['p'])
                        detail+=f" to {line} (distance {hit['distance']:.5f})"
                    progress(100*index//len(names),f'{name}: {detail} at {failed:g} A. Narrowing the scan range.')
                    if dirty:
                        restore_baseline(name,origin);dirty=False
                    save()
                    margin=2*backend.quadrupole_tolerance(name,origin)
                    if failed>origin:
                        upper=max(origin,min((failed+origin)/2,failed-margin))
                        permitted_high=min(permitted_high,upper)
                        high=min(high,permitted_high)
                        if low>=high:
                            low=max(permitted_low,origin-(entry['range_A'][1]-entry['range_A'][0]))
                    elif failed<origin:
                        lower=min(origin,max((failed+origin)/2,failed+margin))
                        permitted_low=max(permitted_low,lower)
                        low=max(low,permitted_low)
                        if low>=high:
                            high=min(permitted_high,origin+(entry['range_A'][1]-entry['range_A'][0]))
                    else:
                        # A failure at the restored baseline gives no evidence against either side.
                        low,high=(low+origin)/2,(high+origin)/2
                    resume.update(range=[low,high],permitted=[permitted_low,permitted_high])
                    if charge_trip is not None and on_trouble is not None:raise charge_trip
                else:raise UnusableBetaGrid(f'{name}: could not find five points meeting ICT and tune clearance limits.')
            except UnusableBetaGrid as exc:
                resume.pop('rows',None)
                if name!='QM7R.2':raise
                skip_reason=str(exc)
            finally:
                if dirty:
                    resume['needs_restore']=True
                    restore_baseline(name,origin)
                    resume.pop('needs_restore')
                    data['restorations'].append(dict(name=name,setting_A=origin))
            if skip_reason:
                check()
                if abs(guarded(name)-origin)>1.e-6:raise RuntimeError(f'{name}: starting setting not restored.')
                ict.good(threshold)
                record=dict(name=name,status='skipped',reason=skip_reason,origin_A=origin,restored=True)
                data['skipped'].append(record)
                progress(100*(index+1)//len(names),f'Skipped {name}: {skip_reason}')
            else:
                record=dict(schema='dr-qmod-1',name=name,source=backend.label,origin_A=origin,
                            backend_id=getattr(backend,'identity',None),completed_at=time(),
                            restored=True,range_A=[low,high],rows=rows,fit=fit)
                data['sessions'].append(record)
            return record

        for index,name in enumerate(names):
            resume={};restarting=False
            while True:
                check()
                try:
                    if resume.get('needs_restore'):
                        restore_baseline(name,origins[name])
                        resume.pop('needs_restore')
                        data['restorations'].append(dict(name=name,setting_A=origins[name]))
                    if restarting:verify_origins()
                    record=measure_magnet(index,name,resume)
                    break
                except OperatorPause:
                    pause(f'{name}: operator pause. Starting current restored.',manual=True)
                    restarting=True
                except Cancelled:
                    raise
                except (ValueError,TypeError,RuntimeError,OSError) as exc:
                    check()
                    if on_trouble is None:raise
                    note=f'{name}: {exc}'
                    if resume.get('needs_restore'):
                        note+=' · Baseline restoration unconfirmed.'
                    pause(note,ict_trip=exc if isinstance(exc,DRICTTrip) and not resume.get('needs_restore') else None)
                    restarting=True
            save()
            if on_magnet:on_magnet(record)
        check()
        while True:
            try:
                verify_origins()
                if pause_requested is not None and pause_requested.is_set():
                    pause('Operator pause. All starting currents restored.',manual=True)
                    continue
                break
            except Cancelled:
                raise
            except (ValueError,RuntimeError,OSError) as exc:
                if on_trouble is None:raise
                pause(f'Final restoration check: {exc}')
        progress(99,f'All {len(names)} trims restored.')
        if fit_xsr and len(data['sessions'])>=3:
            try:data['sr_beta']=fit_completed_sessions(data['sessions'],transport)
            except ValueError as exc:data['sr_beta_note']=f'XSR beta fit unavailable: {exc}'
        elif fit_xsr and data['skipped']:
            data['sr_beta_note']='XSR beta requires at least three measured trims.'
        data['status']='complete';save()
        return data
    except SaveAndEnd as exc:
        data.update(status='saved_and_ended',end_reason=str(exc));save()
        raise
    except Exception as exc:
        data.update(status='interrupted',error=str(exc));save()
        raise
