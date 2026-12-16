"""Joint correction of two measured ZH-to-Y orbit responses using local bump amplitudes."""
from dataclasses import asdict
import numpy as np
from scipy.optimize import LinearConstraint, minimize

from Knobs.DRCorrection.dispersion_bpms import vertical_arc_bpms
from .bump_joint import dispersion_blocks, rf_plan, source_comparison
from .coupling import restore_correctors
from .model import name
from .qm_checkpoint import prepare_destination, save_checkpoint, save_recovery


def cross_metric(pair, mask, scale):
    """Cross-plane RMS relative to each steerer’s fixed baseline horizontal RMS."""
    y = np.asarray(pair['orbit_per_A'])[:, 1, mask]
    return np.sqrt(np.mean((y / scale[:, None]) ** 2, axis=1))


def solve_cross(record, opt, lo, hi):
    base = np.asarray(record['baseline_pair']['orbit_per_A'])
    columns = record['bump_probes']
    span = opt.calibration_mm
    mask = np.asarray(record['enabled'], bool) & np.isfinite(base).all(axis=(0, 1))
    derivatives, variances = [], []
    for col in columns:
        minus, plus = (col[key]['pair'] for key in ('minus', 'plus'))
        ends = np.array([p['orbit_per_A'] for p in (minus, plus)])
        var = np.array([p['variance'] for p in (minus, plus)])
        mask &= np.isfinite(ends).all(axis=(0, 1, 2)) & np.isfinite(var).all(axis=(0, 1, 2))
        derivatives.append((ends[1, :, 1] - ends[0, :, 1]) / (2 * span))
        variances.append(var[:, :, 1].sum(axis=0) / (2 * span)**2)
    if mask.sum() < 4:
        raise ValueError('Too few common enabled BPMs for the cross-response fit')
    scale = np.sqrt(np.mean(base[:, 0, mask]**2, axis=1))
    if np.any(scale < 1.e-10):
        raise ValueError('Unresolved horizontal reference response')
    scaled = np.stack(derivatives, axis=-1)[:, mask] / scale[:, None, None]
    noise = np.stack(variances, axis=-1)[:, mask] / scale[:, None, None]**2
    A = scaled.reshape(-1, len(columns))
    b = (base[:, 1, mask] / scale[:, None]).ravel()
    noise_power = noise.sum(axis=(0,1))
    objective = {}
    if 'baseline_dispersion' in record:
        reference = record['baseline_dispersion']
        arc = vertical_arc_bpms(record['bpm_names']) & np.asarray(record['enabled'],bool)
        eta = np.asarray(reference['xy_mm'])[1]
        base_var = np.asarray(reference['var_y'])
        arc &= np.isfinite(eta) & np.isfinite(base_var)
        slopes, errors = [], []
        for col in columns:
            minus, plus = [col[key]['dispersion'] for key in ('minus','plus')]
            slopes.append((plus['xy_mm'][1]-minus['xy_mm'][1])/(2*span))
            errors.append((plus['var_y']+minus['var_y'])/(2*span)**2)
        slopes, errors = np.array(slopes).T, np.array(errors).T
        arc &= np.isfinite(slopes).all(axis=1) & np.isfinite(errors).all(axis=1)
        if arc.sum()<2:
            raise ValueError('Too few common enabled arc BPMs for the dispersion fit')
        cross_variance = np.asarray(record['baseline_pair']['variance'])[:,1,mask]/scale[:,None]**2
        cross_norm = max(np.linalg.norm(b), np.sqrt(cross_variance.sum()), 1.e-10)
        eta_norm = max(np.linalg.norm(eta[arc]), np.sqrt(base_var[arc].sum()), 1.e-10)
        A = np.vstack([A/cross_norm, slopes[arc]/eta_norm])
        b = np.r_[b/cross_norm, eta[arc]/eta_norm]
        noise_power = noise_power/cross_norm**2 + errors[arc].sum(axis=0)/eta_norm**2
        objective = dict(arc_mask=arc, cross_norm=cross_norm, dispersion_norm_mm=eta_norm)
    u, s, vt = np.linalg.svd(A, full_matrices=False)
    # Each retained singular direction must exceed the propagated BPM noise norm.
    noise_norm = np.sqrt((noise_power * vt**2).sum(axis=1))
    keep = (s > .01 * s[0]) & (s > noise_norm) & (s > 1.e-12)
    if not keep.any():
        raise ValueError('No independent bump response resolved above BPM noise')
    modes = vt[keep].T
    currents = np.asarray(record['knob_A_per_mm'])
    outside = np.asarray(record['outside_indices'], int)
    if len(outside) < 4:
        raise ValueError('Need four common BPMs outside the combined bumps')
    orbit = np.stack([(np.asarray(c['plus']['orbit_mm'])-c['minus']['orbit_mm'])/(2*span)
                      for c in columns], axis=-1).reshape(2, len(mask), -1)
    outside = outside[np.isfinite(orbit[:, outside]).all(axis=(0, 2))]
    if len(outside) < 4:
        raise ValueError('Insufficient measured outside COD response')
    outside_modes = orbit[:, outside] @ modes
    bounds = LinearConstraint(np.vstack([modes, currents @ modes, outside_modes.reshape(-1, keep.sum())]),
                              np.r_[np.full(len(columns), -opt.amplitude_mm), lo, np.full(2*len(outside), -opt.outside_max_mm)],
                              np.r_[np.full(len(columns), opt.amplitude_mm), hi, np.full(2*len(outside), opt.outside_max_mm)])
    def rms_margin(z):
        return 1 - np.mean((outside_modes @ z / opt.outside_rms_mm)**2, axis=1)
    weights = s[keep]
    proj = u[:, keep].T @ b
    fit = minimize(lambda z: .5 * np.sum((weights*z+proj)**2), np.zeros(len(weights)),
                   jac=lambda z: weights*(weights*z+proj), constraints=[bounds,dict(type='ineq',fun=rms_margin)],
                   method='SLSQP', options=dict(ftol=1.e-12,maxiter=500))
    if not fit.success or np.min(rms_margin(fit.x)) < -1.e-7:
        raise ValueError('No bounded cross-response solution: '+fit.message)
    amps = modes @ fit.x
    delta = currents @ amps
    if (np.any(delta < lo-1.e-8) or np.any(delta > hi+1.e-8)
            or np.max(abs(amps)) > opt.amplitude_mm+1.e-8
            or np.max(abs(outside_modes @ fit.x)) > opt.outside_max_mm+1.e-8):
        raise ValueError('Solver exceeded a bump or corrector limit')
    return dict(full_mm=amps, half_mm=amps/2, full_delta_A=delta, mask=mask,
                horizontal_scale=scale, singular_values=s, noise_norm=noise_norm,
                retained=keep, outside_indices=outside, **objective)


def require_state(backend, expected):
    if not backend.same_settings(backend.snapshot(), expected):
        raise ValueError('Machine settings changed; cross-response settings do not match')


def restore_half(backend, data):
    names = data['actuators']
    current = backend.snapshot()
    if backend.same_settings(current,data['baseline']):
        return
    expected = data['half_state']
    if data['status']=='restoration incomplete':
        # A previous restore can have completed only part of the supply list.
        allowed = dict(expected['correctors'])
        tol = getattr(backend,'profile',{}).get('current_tolerance_A',1.e-5)
        for n in names:
            original = data['baseline']['correctors'][n]
            if abs(current['correctors'][n]-original)<=tol:
                allowed[n]=original
        expected = dict(expected,correctors=allowed)
    if not backend.same_settings(current,expected):
        raise ValueError('Machine settings changed since the half trial')
    try:
        restore_correctors(backend, names, [data['baseline']['correctors'][n] for n in names])
        require_state(backend, data['baseline'])
    except Exception:
        data['status']='restoration incomplete'
        raise


def measure_cross(service, targets, steerers, opt, options, path, progress, event, *, source_inputs=None):
    backend = service.backend
    opt.validate()
    fixed = {name(n) for n in options.fixed_actuators}
    if (not targets or len(set(targets)) != len(targets) or len(steerers) != 2 or len(set(steerers)) != 2
            or any(n not in backend.hcorrectors or name(n) in fixed for n in steerers)):
        raise ValueError('Select checked bump groups and two distinct enabled horizontal steerers')
    if not callable(getattr(backend,'sample_xsr',None)):
        raise ValueError('Cross-response trial needs a fresh XSR source')
    joint = source_inputs is not None
    if joint:
        if any(not np.isfinite(source_inputs[k]) or source_inputs[k]<=0 for k in ('beta_m','sigma_delta')):
            raise ValueError('Positive XSR beta Y and RMS dp/p required')
        rf_plan(backend, options)
    prepare_destination(path)
    baseline = backend.snapshot()
    centers = baseline['correctors']
    bpms = list(backend.bpm_names)
    excluded = {name(n) for n in (*options.excluded_bpms, *service.ignored_outside_bpms)}
    enabled = np.array([name(n) not in excluded for n in bpms])
    if joint and np.count_nonzero(enabled & vertical_arc_bpms(bpms))<2:
        raise ValueError('Select at least two enabled arc BPMs for the joint fit')
    data = dict(schema='dr-bump-cross-1',machine=backend.identity,targets=list(targets),steerers=list(steerers),
                options=asdict(opt),bpm_names=bpms,enabled=enabled,baseline=baseline,bump_probes=[],status='measuring')
    if service.response_matrix is not None:
        data['shared_matrix_measured_unix_s']=service.response_matrix.get('measured_unix_s')
    if joint:
        data.update(schema='dr-bump-joint-1',source_inputs=dict(source_inputs),
                    frequency_change_khz=options.frequency_change_khz,momentum_compaction=options.momentum_compaction,
                    rf_blocks=[],half_rf_blocks=[])
    active = set()
    step = 0
    total = 2*len(targets)+2
    def stage(text):
        progress(round(95*step/total), text)
        service.status(event,'cross',text)
    def pair(label):
        nonlocal step
        if list(backend.bpm_names) != bpms:
            raise ValueError('BPM mapping changed during cross-response measurement')
        values, records = [], []
        for j,n in enumerate(steerers):
            stage(f'{label} · {n} → X/Y ({j+1}/2)')
            center = float(backend.read('correctors',[n])[0])
            low, high = np.asarray(backend.limits('correctors',[n]),float)[:,0]
            margin = min(center-low, high-center, opt.max_step_A-abs(center-centers[n]))
            if not np.isfinite(margin) or margin < opt.probe_A-1.e-8:
                raise ValueError(f'{n}: insufficient margin for ±{opt.probe_A:g} A')
            was_active = n in active
            active.add(n)
            def probe_event(update):
                if update['kind']=='status':
                    update=dict(update,message=label+' · '+update['message'])
                event(update)
            column, record = service._probe_pair(n,center,opt.probe_A,opt,(),j,2,probe_event,essential=(),
                                                 outside=(),quality_bpms=enabled,with_variance=True)
            current = float(backend.read('correctors',[n])[0])
            tolerance = getattr(backend,'profile',{}).get('current_tolerance_A',1.e-5)
            if not np.isfinite(current) or abs(current-center)>tolerance:
                raise RuntimeError(f'{n}: cross-probe restoration unconfirmed')
            if not was_active:
                active.remove(n)
            xy, var = column.reshape(2,-1), record['variance'].reshape(2,-1)
            use = enabled & np.isfinite(xy[0]) & np.isfinite(var[0])
            if use.sum()<4 or np.linalg.norm(xy[0,use]) <= max(1.e-10,opt.target_snr*np.sqrt(var[0,use].sum())):
                raise ValueError(f'{n}: insufficient horizontal probe signal')
            values.append(xy); records.append(record)
        step += 1
        return dict(orbit_per_A=np.array(values),variance=np.array([r['variance'].reshape(2,-1) for r in records]),
                    readbacks_A=[r['actual'] for r in records])
    def xsr(label):
        stage(label+' · measuring 10 fresh XSR updates')
        def sample(row):
            progress(round(95*step/total), f"{label} · XSR {row['count']}/10")
        result = backend.sample_xsr(service.cancel,count=10,callback=sample)
        service.check()
        if result['count']!=10 or not result.get('update_verified') or not np.isfinite(result['mean']):
            raise ValueError('Ten fresh XSR measurements required')
        return result
    try:
        service.check()
        data['baseline_orbit_mm'], _ = service.orbit(opt,event=event)
        data['baseline_pair'] = pair('Baseline')
        data['baseline_xsr'] = xsr('Baseline')
        save_checkpoint(path,data)
        common_outside = set(np.flatnonzero(enabled))
        for target in targets:
            require_state(backend,baseline)
            stage(target+' · preparing bump')
            # Filter calibration plot events: these are independent simultaneous-fit columns.
            def status(e):
                if e['kind'] in ('status','bpm_health'):event(e)
            if service.response_matrix is None:
                g=service.calibrate_target(target,opt,options,event=status)
            else:
                g=service.prepare_manual_target(target,opt.calibration_mm,opt,options,lambda *_:None,status)
            service.verify_geometry(g)
            names=g['actuators']
            common_outside.intersection_update(g['outside_indices'])
            col=dict(target=target,actuators=list(names))
            if g.get('local_shape'):
                col.update(internal_bpms=g['internal_bpms'],selection=g['selection'])
            data['bump_probes'].append(col)
            active.update(names)
            for key, amplitude in [('minus',-opt.calibration_mm),('plus',opt.calibration_mm)]:
                obs=service.close_at(g,g['response'],g['knob_A_per_mm'],g['reference_orbit_mm'],amplitude,opt,status)
                col[key]=dict(currents_A=obs['currents_A'],orbit_mm=obs['orbit_mm'],state=obs['state'],
                              pair=pair(f'{target} {amplitude:+.3f} mm'))
                if g.get('local_shape'):
                    for field in ('internal_error_xy_mm','other_sextupoles_y_mm','estimate_bpm_pairs'):
                        col[key][field]=obs[field]
                save_checkpoint(path,data)
            restore_correctors(backend,names,g['centers'])
            require_state(backend,baseline)
            active.difference_update(names)
        names=list(dict.fromkeys(n for col in data['bump_probes'] for n in col['actuators']))
        initial=np.array([centers[n] for n in names])
        gains=np.zeros((len(names),len(targets)))
        for j,col in enumerate(data['bump_probes']):
            gains[[names.index(n) for n in col['actuators']],j]=(col['plus']['currents_A']-col['minus']['currents_A'])/(2*opt.calibration_mm)
        lower,upper=np.asarray(backend.limits('correctors',names),float)
        reserve=np.array([opt.probe_A if n in steerers else 0. for n in names])
        lo=np.maximum(lower-initial,-opt.max_step_A)+reserve
        hi=np.minimum(upper-initial,opt.max_step_A)-reserve
        if not np.isfinite([lo,hi]).all() or (lo>0).any() or (hi<0).any():
            raise ValueError('Insufficient shared current budget for the half trial')
        data.update(actuators=names,knob_A_per_mm=gains,outside_indices=sorted(common_outside))
        if joint:
            require_state(backend,baseline)
            active.update(names)
            probes=[(key+' '+col['target'],col['actuators'],col[key]['currents_A'])
                    for col in data['bump_probes'] for key in ('minus','plus')]
            spectra=dispersion_blocks(service,opt,options,baseline,probes,stage,event,data['rf_blocks'],
                                      lambda: save_checkpoint(path,data))
            data['baseline_dispersion']=spectra['reference']
            for col in data['bump_probes']:
                for key in ('minus','plus'):
                    col[key]['dispersion']=spectra[key+' '+col['target']]
            data['enabled'] &= np.array([n not in service.ignored_outside_bpms for n in bpms])
        sol=data['solution']=solve_cross(data,opt,lo,hi)
        require_state(backend,baseline)
        cmd=initial+.5*sol['full_delta_A']
        data['half_command_A']=cmd
        save_checkpoint(path,data)
        stage('Applying half amplitudes and checking outside COD')
        active.update(names)
        service.move(names,cmd,opt)
        half_state=dict(baseline,correctors={**centers,**dict(zip(names,cmd))})
        require_state(backend,half_state)
        orbit,_=service.orbit(opt,event=event)
        data.update(half_orbit_mm=orbit,half_state=half_state)
        diff=(orbit-data['baseline_orbit_mm']).reshape(2,-1)[:,sol['outside_indices']]
        diff=diff[:,np.isfinite(diff).all(axis=0)]
        if diff.shape[1]<4 or np.max(abs(diff))>opt.outside_max_mm or np.sqrt(np.mean(diff**2,axis=1)).max()>opt.outside_rms_mm:
            raise ValueError('Half trial outside COD exceeds tolerance or lacks valid BPMs')
        data.update(half_outside_max_mm=np.max(abs(diff),axis=1),
                    half_outside_rms_mm=np.sqrt(np.mean(diff**2,axis=1)))
        data['half_pair']=pair('Half amplitude')
        if joint:
            spectra=dispersion_blocks(service,opt,options,half_state,[],stage,event,data['half_rf_blocks'],
                                      lambda: save_checkpoint(path,data))
            data['half_dispersion']=spectra['reference']
        data['half_xsr']=xsr('Half amplitude')
        final=np.asarray(data['half_pair']['orbit_per_A'])
        live_enabled=data['enabled'] & [n not in service.ignored_outside_bpms for n in bpms]
        mask=sol['mask'] & live_enabled & np.isfinite(final).all(axis=(0,1))
        if mask.sum()<4:raise ValueError('Too few common BPMs for the half-amplitude comparison')
        scale=np.sqrt(np.mean(data['baseline_pair']['orbit_per_A'][:,0,mask]**2,axis=1))
        if np.any(scale<1.e-10):raise ValueError('No horizontal reference on comparison BPMs')
        data['comparison']=dict(mask=mask, baseline=cross_metric(data['baseline_pair'],mask,scale),
                                half=cross_metric(data['half_pair'],mask,scale))
        if joint:
            half_eta=data['half_dispersion']['xy_mm'][1]
            arc=sol['arc_mask'] & live_enabled & np.isfinite(half_eta)
            if arc.sum()<2:
                raise ValueError('Insufficient common arc BPMs at half amplitude')
            data['comparison'].update(arc_mask=arc,arc_rms_mm=[
                    np.sqrt(np.mean(data[k]['xy_mm'][1,arc]**2)) for k in ('baseline_dispersion','half_dispersion')])
            data['source_comparison']=source_comparison(data,source_inputs,live_enabled)
        require_state(backend,half_state)
        service.check()
        data['status']='half held'
        save_checkpoint(path,data)
    except BaseException as exc:
        data.update(status='failed',error=str(exc))
        try:
            if active:restore_correctors(backend,sorted(active),[centers[n] for n in sorted(active)])
            require_state(backend,baseline)
            data['status']='baseline restored'
        except Exception as restore_error:
            data['restoration_error']=str(restore_error)
            raise RuntimeError(f'{exc}; baseline restoration unconfirmed: {restore_error}') from restore_error
        finally:
            save_recovery(path,data)
        raise
    progress(100,'Half amplitude measured')
    return data
