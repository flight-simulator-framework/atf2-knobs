"""Fixed-bump beamtime package. Magnet proposals are relative to a measured origin."""
import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from Knobs.DRCorrection.core import Options, serial
from Knobs.DRCorrection.probe_quality import mean_variance
from .dispersion import straight_bpms
from Knobs.DRCorrection.dispersion_bpms import vertical_arc_bpms


REFERENCE = Path(__file__).with_name('reference_rings') / 'shift68.json'


def now():
    return datetime.now(timezone.utc).isoformat()


def open_package(backend_id, conditions, floor_um):
    if not conditions.strip() or not np.isfinite(floor_um) or floor_um <= 0:
        raise ValueError('Specify fixed bump, optical path, charge conditions and round-trip contrast uncertainty.')
    return dict(schema='dr-shift68-1', backend=backend_id, created=now(), conditions=conditions,
                reference_sha256=hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
                reference=json.loads(REFERENCE.read_text()), contrast_floor_um=floor_um,
                points=[], diagnostics=[], origin=None)


def evaluate(run):
    """A disjoint A-B-A bracket is one independent likelihood contribution."""
    ref=run['reference']['predictions']
    prior={p['scale']:p['source_um']-ref[0]['source_um'] for p in ref}
    levels=sorted(prior)
    center=0.
    best=0.
    precision=1.0  # N(1,1) prior on the multiplier of the modelled size change
    numerator=1.0
    cycles=[]
    target=.5
    decision='Measure two independent half-amplitude round trips.'
    for i in range(0,len(run['points'])-2,3):
        a,b,c=run['points'][i:i+3]
        t=np.array([np.mean(p['xsr']['timestamps']) for p in (a,b,c)])
        if a['scale']!=center or c['scale']!=center or b['scale']!=target or not (t[0]<t[1]<t[2]):
            raise ValueError('Invalid round-trip order or timestamps.')
        w=(t[1]-t[0])/(t[2]-t[0])
        y0,y1,y2=[p['xsr']['mean'] for p in (a,b,c)]
        se0,se1,se2=[p['xsr']['sem'] for p in (a,b,c)]
        floor=run['contrast_floor_um']
        sigma=float(np.sqrt(floor**2+se1**2+((1-w)*se0)**2+(w*se2)**2))
        d=y1-((1-w)*y0+w*y2)
        u=prior[target]-prior[center]
        old=numerator/precision
        prediction=old*u
        quality=all(p['operation_ok'] for p in (a,b,c)) and abs(y2-y0)<=3*np.hypot(floor,np.hypot(se0,se2))
        if any(diag.get('changed') and i<=diag.get('after_points',0)<i+3 for diag in run['diagnostics']):
            quality=False
        outside=abs(d-prediction)>3*np.sqrt(sigma**2+u*u/precision)
        accepted=bool(quality and not outside)
        cycles.append(dict(center=center,scale=target,contrast_um=d,sigma_um=sigma,before_fit_um=prediction,
                           residual_um=d-prediction,accepted=accepted))
        if not accepted:
            decision='Hold at baseline. Check operating conditions and baseline recovery, then repeat dispersion and H/V response measurements.'
            target=None
            break
        precision+=(u/sigma)**2
        numerator+=u*d/sigma**2
        series=[s for s in cycles if s['scale']==target]
        weights=np.array([1/s['sigma_um']**2 for s in series])
        mean=np.average([s['contrast_um'] for s in series],weights=weights)
        # Between-cycle scatter prevents overconfident advancement on inconsistent returns.
        scatter=np.std([s['contrast_um'] for s in series],ddof=1)/np.sqrt(len(series)) if len(series)>1 else 0.
        error=max(1/np.sqrt(weights.sum()),scatter)
        if mean>2*error:
            decision='XSR increased. Return to baseline and check dispersion and H/V response.'
            target=None
            break
        if len(series)>=2 and mean+2*error<0 and all(s['contrast_um']<0 for s in series[-2:]):
            best=target
            if target==levels[-1]:
                decision='Reduction confirmed within the calculated range. Verify with independent beta, dispersion and vertical emittance, then recalculate the next candidate.'
                target=None
                break
            center=target if target>=1 else 0.
            target=levels[levels.index(target)+1]
            if prior[target]>=prior[center]:
                target=None
                decision='No improvement predicted at the next point. Verify vertical emittance at the best confirmed point.'
                break
            if center==1:
                # The continuation changes direction in 68-dimensional current space.
                precision,numerator=1.,1.
            decision='Reduction reproduced. Test the local prediction with another center–candidate–center measurement.'
        elif len(series)>=4:
            target=None
            decision='Four round trips did not resolve the effect. Check precision, dispersion and H/V response, and verify beta and vertical emittance independently.'
            break
        else:
            decision='Repeat the same amplitude. If the sign remains uncertain, measure dispersion and H/V response.'
    phase=len(run['points'])%3
    upcoming=(target if phase==1 else center) if target is not None else None
    if upcoming and upcoming not in run['points'][-1]['allowed_scales']:
        upcoming=None
        decision='The proposal exceeds the supply limits at this baseline. Recalculate with current limits.'
    if phase==1 and not run['points'][-1]['operation_ok']:
        upcoming=None
        decision='Initial operating conditions failed. Restore the conditions and start a new package.'
    if phase==2 and not run['points'][-1]['operation_ok']:
        decision='Operating conditions deteriorated. Return to baseline and record the result.'
    if any(d.get('changed') for d in run['diagnostics']):
        decision='Multiple BPMs differ under the same conditions. Recheck at baseline. If reproducible, extend the response measurements and identify the model in a new session.'
        upcoming=center if phase==2 else None
    return dict(cycles=cycles,gain=numerator/precision,gain_sd=precision**-.5,
                best_scale=best,center=center,target=target,
                predicted_next_contrast_um=(prior[target]-prior[center])*numerator/precision if target is not None else None,
                next_scale=upcoming,decision=decision)


def capture_state(backend):
    state=backend.snapshot()
    state['skew_set_A']={n:float(backend.get(backend.mapping[n]['set'])) for n in backend.skews}
    state['main_setpoints']=backend.bump_optics_currents()
    state['calibration']={family:float(backend.get('SAD:SKEWCOR_'+family+'CALIB')) for family in ('SD','SF')}
    return serial(state)


def direction(reference,scale):
    if scale<=1:
        return {n:scale*d for n,d in reference['delta_A'].items()}
    return {n:d+2*(scale-1)*reference['continuation_step_A'][n] for n,d in reference['delta_A'].items()}


def expected_state(backend,run,scale,limits):
    state=copy.deepcopy(run['origin'])
    directions=direction(run['reference'],scale)
    names=list(state['skews'])
    mapped=[n.removeprefix('dr:').removesuffix('$SKEW') for n in names]
    if len(names)!=68 or set(mapped)!=set(directions) or backend.unit('skews')!='A':
        raise ValueError('Could not verify all 68 current readbacks and units.')
    # SD/SF trim converters have an absolute +/-10 A hardware rating.
    lo=np.maximum(limits[0],-10.)
    hi=np.minimum(limits[1],10.)
    currents=np.array([state['skews'][n]+directions[k] for n,k in zip(names,mapped)])
    setpoints=np.array([state['skew_set_A'][n]+directions[k] for n,k in zip(names,mapped)])
    if not np.isfinite([setpoints,currents,lo,hi]).all() or np.any((setpoints<lo-1.e-6)|(setpoints>hi+1.e-6)):
        raise ValueError('Candidate exceeds current supply limits.')
    state['skews']=dict(zip(names,currents.tolist()))
    state['skew_set_A']=dict(zip(names,setpoints.tolist()))
    return state


def check_state(backend,expected,actual):
    if (not backend.same_settings(expected,actual) or
        not all(np.isclose(v,actual['skew_set_A'][n],rtol=0,atol=.0051) for n,v in expected['skew_set_A'].items()) or
        expected['main_setpoints']!=actual['main_setpoints'] or
        expected['calibration']!=actual['calibration']):
        raise ValueError('Skew, steerer, quadrupole, RF or calibration settings differ from the plan.')


def capture_point(backend,cancel,run,scale,ok,shot_note):
    before=capture_state(backend)
    if run['origin'] is None:
        if scale!=0:raise ValueError('Measure the baseline first.')
        run={**run,'origin':before}
    limits=backend.limits('skews',list(run['origin']['skews']))
    expected=expected_state(backend,run,scale,limits)
    check_state(backend,expected,before)
    if not all(np.isclose(before['calibration'][k],v,rtol=.0001,atol=0) for k,v in run['reference']['calibration'].items()):
        raise ValueError('Live k–I calibration differs from the reference model. Recalculate the candidate.')
    xsr=backend.sample_xsr(cancel,count=10)
    tunes=backend.measure_tunes(cancel=cancel)
    if np.shape(tunes['tunes'])!=(2,) or not np.isfinite(tunes['tunes']).all():
        raise ValueError('Could not verify both TBT tunes.')
    charges={}
    for device in ('BTE','DR','LNE'):
        pv=f'BIM:{device}:nparticles'
        try:
            read=backend.metadata(pv)
            value,stamp=float(read['value']),float(read['timestamp'])
            if not np.isfinite([value,stamp]).all():raise ValueError('Invalid charge')
            charges[pv]=dict(value=value,ioc_timestamp=stamp)
        except (ValueError,TypeError,KeyError,RuntimeError,OSError) as exc:
            charges[pv]=dict(error=str(exc))
    after=capture_state(backend)
    check_state(backend,expected,after)
    allowed=[]
    for candidate in [p['scale'] for p in run['reference']['predictions']]:
        try:
            expected_state(backend,run,candidate,limits)
        except ValueError:
            continue
        allowed.append(candidate)
    return serial(dict(allowed_scales=allowed,scale=scale,time=now(),before=before,after=after,xsr=xsr,tunes=tunes,
                       operation_ok=ok,shot_note=shot_note,charge_snapshots=charges,charge_same_shot_verified=False))


def append_point(run,point):
    if evaluate(run)['next_scale']!=point['scale']:
        raise ValueError('Settings differ from the proposed measurement point.')
    stamps=point['xsr']['timestamps']
    if len(stamps)!=10 or not np.isfinite(stamps).all() or np.any(np.diff(stamps)<=0):
        raise ValueError('Could not verify 10 independent XSR updates.')
    if run['points'] and stamps[0]<=run['points'][-1]['xsr']['timestamps'][-1]:
        raise ValueError('Duplicate XSR measurement.')
    return {**run,'points':[*run['points'],point],'origin':run['origin'] or point['before']}


def diagnostic(service,kind,selection,amplitude,excluded,progress):
    """Use the existing restored RF/steerer probes; retain both planes and raw frames."""
    backend=service.backend
    if kind=='dispersion':
        opt=Options(plane='y',bpm_samples=10,frequency_change_khz=amplitude,excluded_bpms=tuple(excluded))
        data=service.observe_current_beam('dispersion',opt)
        _,lo,hi=data['frames'][-3:]
        dp=amplitude*1000/(backend.nominal_frequency_hz*opt.momentum_compaction)
        values=data['full_measured'][:2]
        var=np.array([mean_variance(lo,a)+mean_variance(hi,a) for a in ('x','y')])/dp**2
        unit='mm/(dp/p)'
    else:
        act=backend.hcorrectors if kind=='x' else backend.vcorrectors
        if selection not in act:raise ValueError('Select a steerer.')
        opt=Options(plane=kind,response_source='measured',corrector_probe_A=amplitude,bpm_samples=10,
                    adaptive_probe=True,adaptive_max_probe=amplitude,adaptive_max_pairs=1,
                    fixed_actuators=tuple(n for n in act if n!=selection),excluded_bpms=tuple(excluded))
        data=service.acquire('orbit',opt,progress)
        if data['actuators']!=[selection] or data['set_blocked_reason'] or data['scan_errors']:
            raise ValueError('Could not verify steerer response measurement and restoration.')
        lo,hi=data['orbit_measurements'][-2:]
        span=data['probe_history'][-1]['readback_span']
        values=data['full_response'].reshape(2,-1)
        var=np.array([mean_variance(lo,a)+mean_variance(hi,a) for a in ('x','y')])/span**2
        unit='mm/A'
    valid=np.asarray(data['valid'],bool)&~np.isin(data['names'],excluded)
    if not valid.any():raise ValueError('No valid BPMs for this measurement.')
    return serial(dict(time=now(),kind=kind,actuator=selection if kind!='dispersion' else None,
                       amplitude=amplitude,excluded=list(excluded),names=data['names'],unit=unit,
                       valid=valid,values=values,variance=var,raw=data))


def diagnostic_change(new,previous):
    """RMS across common valid BPMs, with pointwise combined sampling errors (descriptive)."""
    valid=np.array(new['valid']) & np.array(previous['valid'])
    v=np.asarray(new['values'],float)-np.asarray(previous['values'],float)
    variance=np.asarray(new['variance'],float)+np.asarray(previous['variance'],float)
    out={}
    for axis,d,s2 in zip('xy',v,variance):
        region=np.ones_like(valid)
        if new['kind']=='dispersion':
            region=(straight_bpms if axis=='x' else vertical_arc_bpms)(new['names'])
        use=region & valid & np.isfinite(d+s2) & (s2>=0)
        if use.any():
            out[axis]=dict(n=int(use.sum()),rms=float(np.sqrt(np.mean(d[use]**2))),
                           sample_noise=float(np.sqrt(np.mean(s2[use]))),
                           n_above_3sigma=int(np.sum(abs(d[use])>np.maximum(1e-10,3*np.sqrt(s2[use])))))
    return out


def local_optics_model(history,new):
    """Secant along a single current direction, with a genuinely pre-update check."""
    level=new.get('scale')
    if level is None:
        return None
    previous=[d for d in history if d.get('scale') is not None and
              all(d[k]==new[k] for k in ('kind','actuator','names','amplitude','unit','excluded'))]
    result={}
    # Full amplitude belongs to both segments, but they have different 68-current directions.
    for segment,low,high in [('initial',0.,1.),('continuation',1.,2.5)]:
        if not low<=level<=high:
            continue
        def two_levels(observations):
            recent={}
            for d in reversed(observations):
                s=d['scale']
                if low<=s<=high:
                    recent.setdefault(s,d)
                if len(recent)==2:
                    return sorted(recent.items())
            return []
        def line_at(points):
            (left,a),(right,b)=points
            va,vb=[np.asarray(d['values'],float) for d in (a,b)]
            ea,eb=[np.asarray(d['variance'],float) for d in (a,b)]
            good=np.asarray(a['valid']) & np.asarray(b['valid'])
            slope=(vb-va)/(right-left)
            slope_var=(ea+eb)/(right-left)**2
            return left,right,va,vb,ea,eb,good,slope,slope_var
        # Only the first measurement at a new level is a withheld-setting test.
        fit={}
        prior=two_levels(previous)
        if prior and not any(d['scale']==level for d in previous):
            left,right,va,vb,ea,eb,good,_,_=line_at(prior)
            weight=(level-left)/(right-left)
            prediction={**new,'valid':good,'values':va*(1-weight)+vb*weight,
                        'variance':ea*(1-weight)**2+eb*weight**2}
            fit['withheld_setting']=dict(from_times=[d['time'] for _,d in prior],
                                         residual=diagnostic_change(new,prediction))
        pair=two_levels(previous+[new])
        if pair:
            left,right,_,_,_,_,good,slope,slope_var=line_at(pair)
            fit.update(levels=[left,right],from_times=[d['time'] for _,d in pair],
                       slope=np.where(good,slope,np.nan),variance=np.where(good,slope_var,np.nan),
                       units=new['unit']+' per scale',valid=good)
        if fit:
            result[segment]=fit
    return serial(result)


def identify_level(backend,run,state):
    if run['origin'] is None:
        return None
    names=list(run['origin']['skews'])
    limits=backend.limits('skews',names)
    for p in run['reference']['predictions']:
        try:
            check_state(backend,expected_state(backend,run,p['scale'],limits),state)
            return p['scale']
        except ValueError:
            continue
    return None
