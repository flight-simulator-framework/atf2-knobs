"""Saved bump transport; runtime checks never build an RFTrack model."""
import copy
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from .model import name
from Knobs.DRCorrection.backends import MagnetCurrentLimitError
from .bump_local import distances, local_preset, response_at, shape_response, solve_step
from .bump_maps import BumpGeometryUnavailable,BumpLimitUnavailable
from scipy.optimize import linprog


@lru_cache(maxsize=1)
def _catalog():
    data=json.loads(Path(__file__).with_name('bump_presets.json').read_text())
    if data.get('schema')!='dr-bump-presets-2':raise ValueError('Unsupported bump preset schema')
    return data


def bump_preset(target):
    data=_catalog();entry=data['presets'].get(name(target))
    return dict(copy.deepcopy(entry),id=data['id']) if entry else None


def bump_targets():
    return list(_catalog()['presets'])


@lru_cache(maxsize=1)
def bump_shape_groups():
    """Cluster nominal flat bumps by the vertical orbit at all sextupole centers."""
    profiles = json.loads(Path(__file__).with_name('bump_sextupole_profiles.json').read_text())
    names = bump_targets()
    shapes = np.array([[profiles[target].get(magnet, 0.) for magnet in names] for target in names])
    shapes /= np.linalg.norm(shapes, axis=1, keepdims=True)
    similarity = np.abs(shapes @ shapes.T)
    groups = []
    for i in range(len(names)):
        for group in groups:
            if np.all(similarity[i, group] >= .95):
                group.append(i)
                break
        else:
            groups.append([i])
    return [(tuple(names[i] for i in group),
             tuple(m for m in names if any(m in profiles[names[i]] for i in group)))
            for group in groups]


def ranked_bump_groups(rows):
    currents = {r['name']:r['current_A'] for r in rows if r['available']}
    result = []
    for targets, members in bump_shape_groups():
        missing = [m for m in members if m not in currents]
        candidates = sorted(targets, key=lambda m: -abs(currents.get(m, 0.)))
        peak = max((m for m in members if m in currents), key=lambda m: abs(currents[m]), default=None)
        result.append(dict(key=targets[0], candidates=candidates, members=members, missing=missing,
                           peak=peak, current_A=currents.get(peak)))
    # A partial group has no known maximum. Keep it visible below the ranked rows.
    return sorted(result, key=lambda g: (bool(g['missing']), -abs(g['current_A'] or 0.),
                                          -abs(currents.get(g['candidates'][0], 0.))))


@lru_cache(maxsize=1)
def _responses():
    with np.load(Path(__file__).with_name('bump_preset_responses.npz'),allow_pickle=False) as archive:
        return {target:archive[target] for target in bump_targets()}

def ranked_closure_helpers(backend, geometry, leakage, opt, measured=None):
    """Rank same-plane correctors, starting with the largest normalized violation."""
    catalog=_catalog()
    saved={n:i for i,n in enumerate(catalog['bpm_names'])}
    internal={name(n) for n in geometry['internal_bpms']}
    outside=[name(geometry['bpm_names'][i]) for i in geometry['outside_indices']]
    if not set(outside)<=saved.keys():return []
    rows=np.array([saved[n] for n in outside])
    residual=np.asarray(leakage,float).reshape(2,len(outside))
    usable=np.isfinite(residual).all(axis=0)
    if not usable.any():return []
    rows=rows[usable]
    residual=residual[:,usable]
    severity=np.maximum(np.max(abs(residual),axis=1)/opt.outside_max_mm,
                        np.sqrt(np.mean(residual**2,axis=1))/opt.outside_rms_mm)
    families=({name(n):n for n in backend.hcorrectors},{name(n):n for n in backend.vcorrectors})
    used={name(n) for n in [*geometry['actuators'],*geometry.get('fixed_actuators',())]}
    scores={}
    if geometry.get('local_shape'):
        d=distances(geometry['target'])
        bounds=[d[name(n)] for n in geometry['actuators']]
    for target,preset in catalog['presets'].items():
        # Keep the reconstruction interval kick-free: use correctors from
        # presets in a disjoint section, checked in both directions.
        if not geometry.get('local_shape'):
            if not internal.issubset(preset['outside_bpms']) or not set(preset['internal_bpms']).issubset(outside):continue
        for i,n in enumerate(preset['actuators']):
            if n in used or n in scores:continue
            if geometry.get('local_shape') and min(bounds)<=d[n]<=max(bounds):continue
            plane=0 if n in families[0] else 1
            if n not in families[plane] or severity[plane]<=1:continue
            magnet=families[plane][n]
            column=_responses()[target][rows+plane*len(saved),i]
            if measured and magnet in measured:
                actual=np.asarray(measured[magnet]['response_mm_per_A'],float)
                selected=actual[np.asarray(geometry['outside_indices'])[usable]+plane*len(geometry['bpm_names'])]
                if np.isfinite(selected).all():column=selected
            norm=np.linalg.norm(column)
            if norm:
                score=abs(column@residual[plane])/norm
                if score>1.e-12:scores[n]=(severity[plane],score,magnet)
    return [entry[2] for entry in sorted(scores.values(),reverse=True)]


def preset_bpm_issue(preset, usable):
    missing = [n for n in preset['internal_bpms'] if n not in usable]
    if missing:
        return 'Required preset BPM invalid/excluded: ' + ', '.join(missing)
    if sum(n in usable for n in preset['outside_bpms']) < 4:
        return 'Insufficient healthy outside BPMs (need at least four)'
    return ''


def preset_geometry(backend,target,valid,opt,options,*,manual=False):
    """Bind a fixed preset to current BPM ordering, readbacks and supply limits."""
    target=name(target);preset=bump_preset(target)
    if preset is None:raise BumpGeometryUnavailable('No saved preset for '+target)
    if backend.unit('correctors')!='A':raise ValueError('Bump presets require corrector currents in A')
    bpms=list(backend.bpm_names);bpm_map={name(n):i for i,n in enumerate(bpms)}
    magnets={name(n):n for n in backend.hcorrectors+backend.vcorrectors}
    excluded={name(n) for n in options.excluded_bpms};fixed={name(n) for n in options.fixed_actuators}
    usable = {n for n,i in bpm_map.items() if valid[i]} - excluded
    if opt.localize:
        preset=local_preset(target,preset,usable,set(magnets)-fixed)
    try:internal=[bpm_map[n] for n in preset['internal_bpms']]
    except KeyError as exc:raise BumpGeometryUnavailable('Preset BPM absent from acquisition: '+str(exc)) from exc
    issue = preset_bpm_issue(preset, usable)
    if issue:raise BumpGeometryUnavailable(issue)
    try:selected=[magnets[n] for n in preset['actuators']]
    except KeyError as exc:raise BumpGeometryUnavailable('Preset corrector absent from machine: '+str(exc)) from exc
    if any(name(n) in fixed for n in selected):raise BumpGeometryUnavailable('Required preset corrector is excluded/fixed')
    outside=np.array([bpm_map[n] for n in preset['outside_bpms'] if n in usable],int)
    n=len(bpms);reconstruction=np.zeros((4,2*n))
    reconstruction[:,[internal[0],internal[0]+n,internal[1],internal[1]+n]]=preset['reconstruction']
    centers=np.asarray(backend.read('correctors',selected),float)
    try:lower,upper=np.asarray(backend.limits('correctors',selected),float)
    except MagnetCurrentLimitError as exc:raise BumpLimitUnavailable(str(exc)) from exc
    if not np.isfinite(np.r_[centers,lower,upper]).all():raise ValueError('Nonfinite corrector readbacks / limits')
    if opt.localize and preset['shape_helpers']:
        keep=[i for i,magnet in enumerate(selected) if name(magnet) not in preset['shape_helpers']
              or min(centers[i]-lower[i],upper[i]-centers[i])>1.e-6]
        selected=[selected[i] for i in keep]
        centers,lower,upper=centers[keep],lower[keep],upper[keep]
        preset['actuators']=[name(magnet) for magnet in selected]
        preset['shape_helpers']=[n for n in preset['shape_helpers'] if n in preset['actuators']]
    outrows=np.r_[outside,outside+n]
    geometry=dict(target=target,actuators=selected,bpm_names=bpms,positions_m=np.asarray(backend.positions_m).copy(),
        outside_indices=outside,outside_rows=outrows,internal_indices=internal,internal_bpms=[bpms[i] for i in internal],
        reconstruction=reconstruction,centers=centers,limits=[lower,upper],
        source='Saved nominal bump transport; no runtime RFTrack model',model_settings={},model_match_tunes=False,
        selection=dict(method='preset',preset_id=preset['id']),fixed_actuators=list(fixed),
        target_position_note='Target mm inferred from saved nominal transport; corrector response measured on beam')
    if opt.localize:
        geometry['selection'].update(method='localized',shape_helpers=preset['shape_helpers'])
        geometry['local_shape']=dict(bpms=preset['local_bpms'],sextupoles=preset['sextupoles'])
    if manual:return geometry
    saved_names=_catalog()['bpm_names'];saved_n=len(saved_names);response=np.zeros((2*n,len(selected)))
    if opt.localize:
        saved_names=[b for b in saved_names if b.startswith('MB')]
        saved_n=len(saved_names)
        saved_response=response_at(saved_names,preset['actuators'])
    else:
        saved_response=_responses()[target]
    for j,label in enumerate(saved_names):
        if label in bpm_map:
            i=bpm_map[label];response[[i,i+n]]=saved_response[[j,j+saved_n]]
    margin=np.minimum(opt.max_step_A,np.minimum(centers-lower,upper-centers))
    if np.any(margin<=1.e-6):raise BumpLimitUnavailable('Insufficient current margin for bidirectional corrector probes')
    constraint=reconstruction@response
    try:
        if opt.localize:shape_response(geometry,response)
        knob=solve_step(geometry,response[outrows],np.zeros(len(outrows)),constraint,[0,0,1,0],
                              -margin/opt.calibration_mm,margin/opt.calibration_mm)
    except BumpLimitUnavailable as exc:raise BumpLimitUnavailable('Insufficient calibration current budget: '+str(exc)) from exc
    except ValueError as exc:raise BumpGeometryUnavailable('Calibration response solve failed: '+str(exc)) from exc
    leakage=np.column_stack((response[outrows],np.zeros(len(outrows))))
    equality=np.column_stack((constraint,-np.array([0.,0.,1.,0.])))
    bounds=list(zip(np.maximum(lower-centers,-opt.max_step_A),np.minimum(upper-centers,opt.max_step_A)))+[(None,None)]
    objective=np.r_[np.zeros(len(selected)),1.];predicted=[]
    for sign in (1.,-1.):
        fit=linprog(sign*objective,A_eq=equality,b_eq=np.zeros(4),A_ub=np.r_[leakage,-leakage],
            b_ub=np.full(2*len(outrows),opt.outside_max_mm),bounds=bounds,method='highs')
        if fit.status==2:raise BumpLimitUnavailable('Preset/current limits do not give a feasible scan interval')
        if not fit.success:raise BumpGeometryUnavailable('Scan interval solve failed: '+fit.message)
        predicted.append(float(fit.x[-1]))
    width=predicted[1]-predicted[0]
    minimum=opt.scan_widths_mm[-1]
    if width<minimum-1.e-8:
        raise BumpLimitUnavailable(f'Insufficient current budget: predicted scan width {width:.4g} mm < minimum {minimum:.4g} mm')
    geometry.update(model_response=response,model_knob_A_per_mm=knob,predicted_range_mm=predicted,
                    selection_half_range_mm=opt.calibration_mm)
    return geometry
