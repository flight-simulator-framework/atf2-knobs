"""Sequential Q modulation with current, ICT and resonance limits."""
from pathlib import Path
import json
import numpy as np
from Knobs.DRCorrection.core import Cancelled
from .dispersion import quad_limits
from .fresh import updates
from .hardware import quadrupole_supply
from .power_pause import restoration
from .optics import fit_qmod
from .qm_checkpoint import prepare_destination, save_checkpoint
from .qmod_reference import BATCH_TARGETS, PRESETS, REFERENCE
from .sr_beta import fit_sr_beta
from .tune_resonance import DEFAULT_TUNE_CLEARANCE, fractional_pair, predict_tunes, resonance_label, resonance_on_path

ICT = 'BIM:DR:nparticles'


def fit_current_window(requested, allowed, origin, tolerance, *, preferred=None):
    """Keep a usable window or extend its free side just enough for five readings."""
    lower, upper = allowed
    if not np.isfinite([lower,upper,tolerance]).all() or tolerance<0:
        raise ValueError('Invalid current limits or readback tolerance')
    low, high = max(requested[0],lower), min(requested[1],upper)
    spacing = 2*tolerance
    if lower>=upper or np.min(np.diff(np.linspace(lower,upper,5)))<=spacing:
        raise ValueError(f'available interval [{lower:g}, {upper:g}] A cannot fit five points '
                         f'with adjacent spacing > {spacing:g} A')
    if preferred is not None:
        # Prefer the previously narrowed interval. If both sides were narrowed too
        # far, use the remaining interior, still separated from every rejected point.
        inner_low=max(lower,preferred[0])
        inner_high=min(upper,preferred[1])
        if np.min(np.diff(np.linspace(inner_low,inner_high,5)))>spacing:
            lower,upper=inner_low,inner_high
            low,high=max(low,lower),min(high,upper)
    if low<high and np.min(np.diff(np.linspace(low,high,5)))>spacing:
        return low, high
    # Allow 25% spacing headroom if the supply and prior rejections permit it.
    width = min(upper-lower, 5*spacing)
    if width<=0:
        return lower,upper
    center = (low+high)/2 if low<=high else origin
    left = np.clip(center-width/2,lower,upper-width)
    right = min(upper,left+width)
    if np.min(np.diff(np.linspace(left,right,5)))<=spacing:
        return lower,upper
    return float(left),float(right)


def run_batch(backend,cancel,path,progress=lambda *_:None,*,on_tune=None,tune_clearance=DEFAULT_TUNE_CLEARANCE,targets=None,full_span_A=None,use_presets=True):
    if not np.isfinite(tune_clearance) or tune_clearance<=0:
        raise ValueError('Tune clearance must be finite and positive')
    names=list(PRESETS if targets is None else targets)
    if not names or len(set(names))!=len(names) or set(names)-set(BATCH_TARGETS):
        raise ValueError('Select supported, distinct beta scan targets')
    if (not use_presets or any(n not in PRESETS for n in names)) and (full_span_A is None or not np.isfinite(full_span_A) or full_span_A<=0):
        raise ValueError('Enter a positive full current span')
    path=Path(path)
    prepare_destination(path)
    transport=json.loads(REFERENCE.read_text())
    for plane in transport['planes'].values():
        plane['bpms']=[r for r in plane['bpms'] if r['name'] in names]
    data=dict(schema='dr-qmod-xsr-1',status='preflight',source=backend.label,
              ict_pv=ICT,charge_fraction=.90,presets_A={},targets=names,full_span_A=full_span_A,transport=transport,
              tune_clearance=tune_clearance,resonance_orders=[1,2,3,4],sessions=[],attempts=[],restorations=[])
    def save():save_checkpoint(path,data)
    def check():
        if cancel.is_set():raise Cancelled('QM beta measurement cancelled.')
    def ict():
        r=next(updates(backend.metadata,[ICT],1,cancel,timeout_s=backend.profile.get('update_timeout_s',15.)))[ICT]
        value=float(r['value'])
        if not np.isfinite(value) or value<0:raise ValueError('Invalid DR ICT')
        return dict(value=value,timestamp=float(r['timestamp']))
    def guarded(name):
        p=quadrupole_supply(backend,name)
        setting=float(backend.get(p['set']))
        actual=float(backend.quadrupole_current(name))
        if not np.isfinite([setting,actual]).all() or abs(actual-setting)>backend.quadrupole_tolerance(name,setting):
            raise ValueError(f'{name} starting setpoint {setting:g} A differs from readback {actual:g} A.')
        return setting

    try:
        backend.validate_tune_measurement()
        origins={};ranges={};supply_limits={}
        for name in names:
            check();origin=guarded(name);lo,hi=quad_limits(backend,name)
            if not np.isfinite([lo,hi]).all() or lo>=hi:raise ValueError('Invalid limits: '+name)
            if use_presets and name in PRESETS:low,high=PRESETS[name]
            else:low,high=origin-full_span_A/2,origin+full_span_A/2
            data['presets_A'][name]=[low,high]
            supply_limits[name]=[lo,hi]
            if high<lo or low>hi:
                low=high=origin
            else:
                low,high=max(low,lo),min(high,hi)
            backend.validate_quadrupole_targets(name,[origin,low,high])
            origins[name]=origin;ranges[name]=[low,high]
        data.update(origin_A=origins,limited_ranges_A=ranges,supply_limits_A=supply_limits,range_adjustments=[])
        baseline=[ict() for _ in range(3)]
        start=float(np.median([r['value'] for r in baseline]))
        if start<=0:raise ValueError('Starting ICT must be positive.')
        threshold=.9*start
        data.update(status='measuring',baseline_ict=baseline,reference_ict=start,minimum_ict=threshold)
        save()
        def recovered():
            for _ in range(3):
                sample=ict()
                if sample['value']>=threshold:return sample
            raise RuntimeError('ICT did not recover to 90% at the starting current.')
        for index,name in enumerate(names):
            check();origin=origins[name];low,high=ranges[name]
            if guarded(name)!=origin:raise RuntimeError('Setpoint changed after start: '+name)
            @restoration
            def restore():
                backend.restore_quadrupole_current(name,origin)
                if abs(guarded(name)-origin)>1.e-6:raise RuntimeError('Could not verify restoration to the starting current: '+name)
            permitted_low,permitted_high=supply_limits[name]
            preferred_low,preferred_high=permitted_low,permitted_high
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
            try:
                for attempt in range(1,10):
                    check()
                    live_low,live_high=quad_limits(backend,name)
                    if not np.isfinite([live_low,live_high]).all() or live_low>=live_high:
                        raise ValueError(f'{name}: invalid supply limits')
                    allowed=(max(permitted_low,live_low),min(permitted_high,live_high))
                    previous=[low,high]
                    tolerance=backend.quadrupole_tolerance(name,origin)
                    try:
                        low,high=fit_current_window(previous,allowed,origin,tolerance,preferred=(preferred_low,preferred_high))
                    except ValueError as exc:
                        data['range_adjustments'].append(dict(name=name,requested_A=previous,
                            allowed_A=allowed,readback_tolerance_A=tolerance,error=str(exc)))
                        raise ValueError(f'{name}: {exc}') from exc
                    if previous!=[low,high]:
                        data['range_adjustments'].append(dict(name=name,requested_A=previous,
                            allowed_A=allowed,range_A=[low,high],readback_tolerance_A=tolerance))
                        progress(100*index//len(names),f'{name}: adjusted range to [{low:g}, {high:g}] A for five distinct readings.')
                        save()
                    grid=np.linspace(low,high,5)
                    backend.validate_quadrupole_targets(name,[origin,*grid])
                    rows=[];failed=None
                    entry=dict(name=name,range_A=[low,high],points=[])
                    data['attempts'].append(entry)
                    progress(100*index//len(names),f'{name}: checking starting tunes at {origin:g} A')
                    baseline_ict=recovered()
                    baseline_reading,start_pair=read_pair(origin)
                    entry['starting_tune']=baseline_reading
                    hit=resonance_on_path(start_pair,start_pair,tune_clearance)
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
                    reason='ICT below 90%'
                    for value,is_pilot in steps:
                        check()
                        label='tune probe' if is_pilot else f'point {len(rows)+1}/5'
                        progress((100*index+len(rows)*20)//len(names),f'{name} ({index+1}/{len(names)}) {label}, {value:+.3f} A, range {low:.3f} – {high:.3f} A')
                        point=dict(target_A=float(value),tune_probe=is_pilot)
                        entry['points'].append(point)
                        target_k=backend.quadrupole_k1l(name,float(value))
                        last_pair=history[-1][1]
                        for estimate in predict_tunes(history,target_k,reference_beta):
                            hit=resonance_on_path(last_pair,estimate,tune_clearance)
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
                        point['before_ict']=baseline_ict if at_start else ict()
                        if point['before_ict']['value']<threshold:
                            failed=value;break
                        reading,pair=(baseline_reading,start_pair) if at_start else read_pair(value)
                        point['tunes']=pair.tolist()
                        hit=resonance_on_path(last_pair,pair,tune_clearance)
                        if hit:
                            point['resonance']=hit
                            reason='measured resonance approach'
                            failed=value
                            break
                        point['after_ict']=ict()
                        if point['after_ict']['value']<threshold:
                            failed=value;break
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
                    if failed is None:break
                    entry.update(rejected_A=float(failed),reason=reason)
                    detail=reason
                    if 'resonance' in point:
                        line=resonance_label(hit['m'],hit['n'],hit['p'])
                        detail+=f" to {line} (distance {hit['distance']:.5f})"
                    progress(100*index//len(names),f'{name}: {detail} at {failed:g} A. Narrowing the scan range.')
                    if dirty:
                        restore();dirty=False
                    save()
                    if failed>origin:
                        permitted_high=min(permitted_high,max(origin,failed-max(2*tolerance,1.e-9)))
                        preferred_high=min(preferred_high,(failed+origin)/2)
                        high=min(high,preferred_high)
                    elif failed<origin:
                        permitted_low=max(permitted_low,min(origin,failed+max(2*tolerance,1.e-9)))
                        preferred_low=max(preferred_low,(failed+origin)/2)
                        low=max(low,preferred_low)
                    else:
                        # A failure at the restored baseline gives no evidence against either side.
                        low,high=(low+origin)/2,(high+origin)/2
                else:raise ValueError(f'{name}: could not find five points meeting ICT and tune clearance limits.')
            finally:
                if dirty:
                    restore()
                    data['restorations'].append(dict(name=name,setting_A=origin))
            rows.sort(key=lambda r:r['current_A'])
            fit=fit_qmod([r['k1l'] for r in rows],[r['tunes'] for r in rows])
            data['sessions'].append(dict(schema='dr-qmod-1',name=name,source=backend.label,origin_A=origin,
                                         restored=True,range_A=[low,high],rows=rows,fit=fit))
            save()
        check()
        for name,origin in origins.items():
            if abs(guarded(name)-origin)>1.e-6:raise RuntimeError('Final setting differs from the starting value: '+name)
        progress(99,f'All {len(names)} trims restored.')
        if len(names)>=3:
            data['sr_beta']={axis:fit_sr_beta(names,[r['fit']['beta_m'][i] for r in data['sessions']],
                                           transport['planes'][axis]) for i,axis in enumerate(('x','y'))}
            if any(len(fit['names'])!=len(names) for fit in data['sr_beta'].values()):
                raise ValueError('XSR fit requires valid betas for the selected trims')
        data['status']='complete';save()
        return data
    except Exception as exc:
        data.update(status='interrupted',error=str(exc));save()
        raise
